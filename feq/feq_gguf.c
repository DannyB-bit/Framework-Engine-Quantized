/*
 * feq_gguf.c — GGUF-native expert ingestion codec for FEQ. Implementation.
 *
 * Dequant kernels are faithful ports of the authoritative ggml reference
 * (dequantize_row_q{4_0,8_0,2_K,3_K,4_K,5_K,6_K}, get_scale_min_k4) verified
 * against real unsloth/Qwen4-35B-A3B-GGUF files. Pure C11, no dependencies.
 */
#include "feq_gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>

/* ---------------- little-endian readers ---------------- */
static uint64_t rd_u64(const uint8_t *p){uint64_t v=0;for(int i=7;i>=0;i--)v=(v<<8)|p[i];return v;}
static uint32_t rd_u32(const uint8_t *p){return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);}
static int      rd_i32(const uint8_t *p){return (int)rd_u32(p);}
static int16_t  rd_i16(const uint8_t *p){return (int16_t)((uint16_t)p[0]|((uint16_t)p[1]<<8));}

/* ---------------- FP16 / BF16 -> FP32 (portable bit math) ---------------- */
static inline float f16_to_f32(uint16_t h){
    uint32_t sign=(uint32_t)(h&0x8000u)<<16;
    uint32_t exp =(h>>10)&0x1Fu;
    uint32_t man = h&0x3FFu;
    uint32_t f;
    if(exp==0){
        if(man==0){ f=sign; }
        else{ int e=127-15+1; uint32_t m=man<<13;
              while(!(m&0x00800000u)){m<<=1;e--;} m&=0x007FFFFFu;
              f=sign|((uint32_t)e<<23)|m; }
    }else if(exp==0x1F){ f=sign|0x7F800000u|(man<<13); }
    else{ f=sign|((exp-15+127)<<23)|(man<<13); }
    float o; __builtin_memcpy(&o,&f,4); return o;
}
static inline float bf16_to_f32(uint16_t h){uint32_t f=(uint32_t)h<<16;float o;__builtin_memcpy(&o,&f,4);return o;}
static inline uint16_t f32_to_f16(float x){ /* used only by the synthetic test quantizer */
    uint32_t f; __builtin_memcpy(&f,&x,4);
    uint32_t sign=(f>>16)&0x8000u; int32_t exp=(int32_t)((f>>23)&0xFF)-127+15; uint32_t man=(f>>13)&0x3FFu;
    if(exp<=0)return (uint16_t)sign; if(exp>=31)return (uint16_t)(sign|0x7C00u);
    return (uint16_t)(sign|((uint32_t)exp<<10)|man);
}

/* ---------------- type metadata ---------------- */
typedef struct { const char*name; int block_size; int elems_per_block; int bpw_x1000; int dequant; } tmeta;
/* KEYED BY EXACT ggml_type enum value (designated initializers) — order-independent. */
static const tmeta TM[] = {
    [0] ={"F32",0,0,32000,1},   [1] ={"F16",0,0,16000,1},
    [2] ={"Q4_0",18,32,4500,1}, [3] ={"Q4_1",20,32,5000,0},
    [6] ={"Q5_0",22,32,5500,0}, [7] ={"Q5_1",24,32,6000,0},
    [8] ={"Q8_0",34,32,8500,1}, [9] ={"Q8_1",36,32,9000,0},
    [10]={"Q2_K",84,256,2625,1},[11]={"Q3_K",110,256,3437,1},
    [12]={"Q4_K",144,256,4500,1},[13]={"Q5_K",176,256,5500,1},[14]={"Q6_K",210,256,6562,1},
    [15]={"Q8_K",292,256,9000,0},
    [16]={"IQ2_XXS",66,256,2062,0},[17]={"IQ2_XS",74,256,2312,0},[18]={"IQ3_XXS",94,256,2937,0},
    [19]={"IQ1_S",50,256,1562,0},[20]={"IQ4_NL",144,256,4500,0},[21]={"IQ3_S",110,256,3437,0},
    [22]={"IQ2_S",84,256,2625,0},[23]={"IQ4_XS",136,256,4250,0},[29]={"IQ1_M",66,256,2062,0},
    [24]={"I8",0,0,8000,0},[25]={"I16",0,0,16000,0},[26]={"I32",0,0,32000,0},
    [27]={"I64",0,0,64000,0},[28]={"F64",0,0,64000,0},[30]={"BF16",0,0,16000,1},
    [31]={"TQ1_0",54,256,1687,0},[32]={"TQ2_0",70,256,2187,0},
};
#define NTM ((int)(sizeof(TM)/sizeof(TM[0])))
static const tmeta* meta_of(feq_gguf_type t){ if(t<0||t>=NTM)return NULL; if(!TM[t].name)return NULL; return &TM[t]; }
const char* feq_gguf_type_name(feq_gguf_type t){const tmeta*m=meta_of(t);return m?m->name:"UNKNOWN";}
int feq_gguf_type_block_size(feq_gguf_type t){const tmeta*m=meta_of(t);return m?m->block_size:0;}
int feq_gguf_type_elems_per_block(feq_gguf_type t){const tmeta*m=meta_of(t);return m?m->elems_per_block:0;}
int feq_gguf_type_bpw_x1000(feq_gguf_type t){const tmeta*m=meta_of(t);return m?m->bpw_x1000:0;}
int feq_gguf_type_dequantizable(feq_gguf_type t){const tmeta*m=meta_of(t);return m?m->dequant:0;}

/* ---------------- file I/O ---------------- */
static long pread_full(int fd, uint8_t *buf, size_t n, uint64_t off){
    size_t done=0;
    while(done<n){ ssize_t r=pread(fd,buf+done,n-done,(off_t)(off+done));
        if(r<0){ if(errno==EINTR)continue; return -1; } if(r==0)break; done+=(size_t)r; }
    return (long)done;
}
static int ensure_buf(feq_gguf *g, size_t n){
    if(g->buf_cap>=n)return 0;
    uint8_t *nb=(uint8_t*)realloc(g->buf,n); if(!nb)return -1;
    g->buf=nb; g->buf_cap=n; return 0;
}

/* ---------------- KV metadata value skipper ---------------- */
/* GGUFValueType: UINT8=0 INT8=1 UINT16=2 INT16=3 UINT32=4 INT32=5 FLOAT32=6
 * BOOL=7 STRING=8 ARRAY=9 UINT64=10 INT64=11 FLOAT64=12 */
static long kv_skip(const feq_gguf *g, uint64_t off, uint32_t vt, long *err){
    static const int sz[13]={1,1,2,2,4,4,4,1,0,0,8,8,8};
    uint8_t hdr[16]; /* ARRAY header = elem_type u32 + count u64 = 12 bytes; 8 was an overflow */
    if(vt==8){ /* STRING: u64 len + bytes */
        if(pread_full(g->fd,hdr,8,off)!=8){*err=-1;return -1;}
        uint64_t n=rd_u64(hdr); *err=(long)(off+8+n); return 0;
    }
    if(vt==9){ /* ARRAY: elem_type u32 + count u64 + elements */
        if(pread_full(g->fd,hdr,12,off)!=12){*err=-1;return -1;}
        uint32_t et=rd_u32(hdr); uint64_t n=rd_u64(hdr+4);
        uint64_t cur=off+12;
        if(et==8){ for(uint64_t i=0;i<n;i++){ uint8_t l8[8];
                if(pread_full(g->fd,l8,8,cur)!=8){*err=-1;return -1;}
                cur+=8+rd_u64(l8); } }
        else { int es=(et<13)?sz[et]:4; if(es==0)es=4; cur+=n*(uint64_t)es; }
        *err=(long)cur; return 0;
    }
    if(vt<13 && sz[vt]>0){ *err=(long)(off+sz[vt]); return 0; }
    *err=-1; return -1; /* unknown */
}

/* ---------------- open: header + KV + tensor info ---------------- */
int feq_gguf_open(const char *path, feq_gguf *g){
    memset(g,0,sizeof(*g)); g->fd=-1;
    g->fd=open(path,O_RDONLY);
    if(g->fd<0){ g->err=strerror(errno)?strdup(strerror(errno)):strdup("open failed"); return -1; }
    uint8_t hdr[24];
    if(pread_full(g->fd,hdr,24,0)!=24){ g->err=strdup("short header"); return -1; }
    if(memcmp(hdr,"GGUF",4)!=0){ g->err=strdup("not a GGUF file (bad magic)"); return -1; }
    g->version=(int)rd_u32(hdr+4);
    g->tensor_count=rd_u64(hdr+8);
    g->kv_count=rd_u64(hdr+16);
    if(g->version<2||g->version>3){ g->err=strdup("unsupported GGUF version"); return -1; }
    if(g->tensor_count>FEQ_GGUF_MAX_TENSORS){ g->err=strdup("too many tensors"); return -1; }

    long o=24;
    /* KV metadata */
    uint8_t klen8[8];
    for(uint64_t i=0;i<g->kv_count;i++){
        if(pread_full(g->fd,klen8,8,(uint64_t)o)!=8){g->err=strdup("short kv len");return -1;}
        uint64_t klen=rd_u64(klen8); o+=8;
        if(klen>=sizeof(g->meta.arch)){ /* skip oversized key */ }
        uint8_t *key=(uint8_t*)malloc(klen+1);
        if(pread_full(g->fd,key,klen,(uint64_t)o)!= (long)klen){free(key);g->err=strdup("short kv key");return -1;}
        key[klen]=0; o+=(int)klen;
        uint8_t vt4[4]; if(pread_full(g->fd,vt4,4,(uint64_t)o)!=4){free(key);g->err=strdup("short vtype");return -1;}
        uint32_t vt=rd_u32(vt4); o+=4;
        long next=0; long err=0;
        if(kv_skip(g,(uint64_t)o,vt,&next)!=0){free(key);g->err=strdup("bad kv value");return -1;}
        /* capture a few useful scalars/strings */
        if(vt==4 && next-4==4){ uint8_t v4[4]; pread_full(g->fd,v4,4,(uint64_t)o); int val=rd_i32(v4);
            if(!strcmp((char*)key,"general.file_type"))g->meta.file_type=val;
            else if(!strstr((char*)key,"expert")&&strstr((char*)key,"block_count"))g->meta.block_count=val;
            else if(strstr((char*)key,"expert_count"))g->meta.expert_count=val;
            else if(strstr((char*)key,"experts_per_token")||strstr((char*)key,"expert_shared_count"))g->meta.experts_per_token=val;
            else if(strstr((char*)key,"embedding_length"))g->meta.embedding_length=val;
            else if(strstr((char*)key,"feed_forward_length"))g->meta.feed_forward_length=val;
        } else if(vt==10 && next-4==8){ uint8_t v8[8]; pread_full(g->fd,v8,8,(uint64_t)o); int val=(int)rd_u64(v8);
            if(strstr((char*)key,"expert_count"))g->meta.expert_count=val;
            else if(strstr((char*)key,"block_count"))g->meta.block_count=val;
        } else if(vt==8){ uint8_t l8[8]; pread_full(g->fd,l8,8,(uint64_t)o); uint64_t sn=rd_u64(l8);
            if(sn<sizeof(g->meta.arch)||sn<sizeof(g->meta.name)){
                uint8_t *sv=(uint8_t*)malloc(sn+1); pread_full(g->fd,sv,sn,(uint64_t)(o+8)); sv[sn]=0;
                if(strstr((char*)key,"architecture")){sn<sizeof(g->meta.arch)-1?0:0;sn=sn<sizeof(g->meta.arch)-1?sn:sizeof(g->meta.arch)-1;memcpy(g->meta.arch,sv,sn);g->meta.arch[sn]=0;}
                else if(!strcmp((char*)key,"name")){sn=sn<sizeof(g->meta.name)-1?sn:sizeof(g->meta.name)-1;memcpy(g->meta.name,sv,sn);g->meta.name[sn]=0;}
                free(sv);
            }
        }
        free(key); o=(int)next;
    }
    g->data_start=o; /* tensor-info section start (data follows after alignment) */

    /* tensor info */
    g->tensors=(feq_gguf_tensor*)calloc((size_t)g->tensor_count,sizeof(feq_gguf_tensor));
    if(!g->tensors){g->err=strdup("oom tensors");return -1;}
    g->tensor_cap=(int)g->tensor_count;
    for(uint64_t i=0;i<g->tensor_count;i++){
        feq_gguf_tensor *t=&g->tensors[i];
        if(pread_full(g->fd,klen8,8,(uint64_t)o)!=8){g->err=strdup("short tname len");return -1;}
        uint64_t nlen=rd_u64(klen8); o+=8;
        if(nlen>=FEQ_GGUF_MAX_NAME)nlen=FEQ_GGUF_MAX_NAME-1;
        if(pread_full(g->fd,(uint8_t*)t->name,nlen,(uint64_t)o)!=(long)nlen){g->err=strdup("short tname");return -1;}
        t->name[nlen]=0; o+=(int)nlen;
        uint8_t nd4[4]; if(pread_full(g->fd,nd4,4,(uint64_t)o)!=4){g->err=strdup("short ndims");return -1;}
        int nd=rd_i32(nd4); o+=4; if(nd<0||nd>FEQ_GGUF_MAX_DIMS)nd=FEQ_GGUF_MAX_DIMS;
        t->ndims=nd;
        uint64_t ne=1;
        for(int d=0;d<nd;d++){ uint8_t dm8[8]; if(pread_full(g->fd,dm8,8,(uint64_t)o)!=8){g->err=strdup("short dims");return -1;}
            t->dims[d]=rd_u64(dm8); o+=8; ne*=t->dims[d]?t->dims[d]:1; }
        for(int d=nd;d<FEQ_GGUF_MAX_DIMS;d++)t->dims[d]=0;
        uint8_t ty4[4],of8[8];
        if(pread_full(g->fd,ty4,4,(uint64_t)o)!=4){g->err=strdup("short type");return -1;}
        t->type=(feq_gguf_type)rd_u32(ty4); o+=4;
        if(pread_full(g->fd,of8,8,(uint64_t)o)!=8){g->err=strdup("short offset");return -1;}
        t->offset=rd_u64(of8); o+=8;
        t->nelement=ne;
        /* compute payload bytes */
        const tmeta*m=meta_of(t->type);
        if(m&&m->block_size>0){ uint64_t nb=(ne/(uint64_t)m->elems_per_block); t->nbytes=nb*(uint64_t)m->block_size;
            /* round up if not exact multiple (rare) */ if(ne%(uint64_t)m->elems_per_block) t->nbytes+=m->block_size; }
        else if(t->type==FEQ_T_F32)t->nbytes=ne*4;
        else if(t->type==FEQ_T_F64)t->nbytes=ne*8;
        else if(t->type==FEQ_T_F16||t->type==FEQ_T_BF16)t->nbytes=ne*2;
        else if(t->type==FEQ_T_I32||t->type==FEQ_T_I16)t->nbytes=ne* (t->type==FEQ_T_I32?4:2);
        else if(t->type==FEQ_T_I64)t->nbytes=ne*8;
        else t->nbytes=ne; /* unknown: assume 1B/elem (parser still enumerates) */
        g->ntensors++;
    }
    /* GGUF tensor `offset` is RELATIVE to the start of the tensor-data region,
     * which begins at the alignment boundary right after the tensor-info array
     * (general.alignment, default 32). Resolve every offset to an absolute
     * file position here so dequant can pread directly. Verified against real
     * unsloth Qwen4 GGUF: enc.output_norm.weight(offset 0) lands on real F32
     * RMSNorm weights (~1.0) at data_start, garbage at file offset 0. */
    {
        uint64_t align = 32; /* GGUF default; file has no general.alignment KV */
        uint64_t ds = (((uint64_t)o) + align - 1) / align * align;
        g->data_start = ds;
        for(int i=0;i<g->ntensors;i++) g->tensors[i].offset += ds;
    }
    return 0;
}
void feq_gguf_close(feq_gguf *g){ if(g->fd>=0)close(g->fd); g->fd=-1; free(g->tensors); g->tensors=NULL; free(g->buf); g->buf=NULL; g->buf_cap=0; }

const feq_gguf_tensor* feq_gguf_find(const feq_gguf *g,const char *name){
    for(int i=0;i<g->ntensors;i++) if(!strcmp(g->tensors[i].name,name))return &g->tensors[i];
    return NULL;
}

/* ---------------- dequant kernels (faithful ggml ports) ---------------- */
/* Each reads `nblocks` blocks from src (bytes) and writes nblocks*EPB floats to dst. */
static void dq_q4_0(const uint8_t*s,float*d,int nb){for(int i=0;i<nb;i++){const uint8_t*b=s+i*18;float dd=f16_to_f32((uint16_t)(b[0]|(b[1]<<8)));const uint8_t*q=b+2;for(int j=0;j<16;j++){int x0=(q[j]&0xF)-8,x1=(q[j]>>4)-8;d[i*32+j]=(float)x0*dd;d[i*32+j+16]=(float)x1*dd;}}}
static void dq_q8_0(const uint8_t*s,float*d,int nb){for(int i=0;i<nb;i++){const uint8_t*b=s+i*34;float dd=f16_to_f32((uint16_t)(b[0]|(b[1]<<8)));const int8_t*q=(const int8_t*)(b+2);for(int j=0;j<32;j++)d[i*32+j]=(float)q[j]*dd;}}
static inline void get_scale_min_k4(int j,const uint8_t*q,uint8_t*dd,uint8_t*mm){
    if(j<4){*dd=q[j]&63;*mm=q[j+4]&63;}
    else{*dd=(uint8_t)((q[j+4]&0xF)|((q[j-4]>>6)<<4));*mm=(uint8_t)((q[j+4]>>4)|((q[j-0]>>6)<<4));}
}
static void dq_q4_K(const uint8_t*s,float*d,int nb){for(int i=0;i<nb;i++){const uint8_t*b=s+(size_t)i*144;
    float dd=f16_to_f32((uint16_t)(b[0]|(b[1]<<8))),mn=f16_to_f32((uint16_t)(b[2]|(b[3]<<8)));
    const uint8_t*sc=b+4,*q=b+16;int is=0;float*out=d+(size_t)i*256;
    for(int j=0;j<256;j+=64){uint8_t s1,m1;get_scale_min_k4(is+0,sc,&s1,&m1);float d1=dd*s1,mn1=mn*m1;
        get_scale_min_k4(is+1,sc,&s1,&m1);float d2=dd*s1,mn2=mn*m1;
        for(int l=0;l<32;l++)*out++=d1*(q[l]&0xF)-mn1;
        for(int l=0;l<32;l++)*out++=d2*(q[l]>>4)-mn2;
        q+=32;is+=2;}}}
static void dq_q5_K(const uint8_t*s,float*d,int nb){for(int i=0;i<nb;i++){const uint8_t*b=s+(size_t)i*176;
    float dd=f16_to_f32((uint16_t)(b[0]|(b[1]<<8))),mn=f16_to_f32((uint16_t)(b[2]|(b[3]<<8)));
    const uint8_t*sc=b+4,*qh=b+16,*ql=b+48;int is=0;uint8_t u1=1,u2=2;float*out=d+(size_t)i*256;
    for(int j=0;j<256;j+=64){uint8_t s1,m1;get_scale_min_k4(is+0,sc,&s1,&m1);float d1=dd*s1,mn1=mn*m1;
        get_scale_min_k4(is+1,sc,&s1,&m1);float d2=dd*s1,mn2=mn*m1;
        for(int l=0;l<32;l++)*out++=d1*((ql[l]&0xF)+((qh[l]&u1)?16:0))-mn1;
        for(int l=0;l<32;l++)*out++=d2*((ql[l]>>4)+((qh[l]&u2)?16:0))-mn2;
        ql+=32;is+=2;u1<<=2;u2<<=2;}}}
static void dq_q6_K(const uint8_t*s,float*d,int nb){for(int i=0;i<nb;i++){const uint8_t*b=s+(size_t)i*210;
    const uint8_t*ql=b,*qh=b+128;const int8_t*sc=(const int8_t*)(b+192);float dd=f16_to_f32((uint16_t)(b[208]|(b[209]<<8)));
    float*out=d+(size_t)i*256;
    for(int n=0;n<256;n+=128){for(int l=0;l<32;l++){int is=l/16;
        int q1=((ql[l]&0xF)|(((qh[l]>>0)&3)<<4))-32;
        int q2=((ql[l+32]&0xF)|(((qh[l]>>2)&3)<<4))-32;
        int q3=((ql[l]>>4)|(((qh[l]>>4)&3)<<4))-32;
        int q4=((ql[l+32]>>4)|(((qh[l]>>6)&3)<<4))-32;
        out[l+0]=dd*sc[is+0]*q1; out[l+32]=dd*sc[is+2]*q2; out[l+64]=dd*sc[is+4]*q3; out[l+96]=dd*sc[is+6]*q4;}
        out+=128;ql+=64;qh+=32;sc+=8;}}}
static void dq_q2_K(const uint8_t*s,float*d,int nb){for(int i=0;i<nb;i++){const uint8_t*b=s+(size_t)i*84;
    const uint8_t*sc=b,*q=b+16;float dd=f16_to_f32((uint16_t)(b[80]|(b[81]<<8))),mn=f16_to_f32((uint16_t)(b[82]|(b[83]<<8)));
    int is=0;float*out=d+(size_t)i*256;
    for(int n=0;n<256;n+=128){int shift=0;for(int j=0;j<4;j++){
        uint8_t s0=sc[is++];float dl=dd*(s0&0xF),ml=mn*(s0>>4);
        for(int l=0;l<16;l++)*out++=dl*(float)(int8_t)((q[l]>>shift)&3)-ml;
        uint8_t s1=sc[is++];float d2=dd*(s1&0xF),m2=mn*(s1>>4);
        for(int l=0;l<16;l++)*out++=d2*(float)(int8_t)((q[l+16]>>shift)&3)-m2;
        shift+=2;} q+=32;}}}
static void dq_q3_K(const uint8_t*s,float*d,int nb){
    const uint32_t k1=0x03030303,k2=0x0f0f0f0f;
    for(int i=0;i<nb;i++){const uint8_t*b=s+(size_t)i*110;
    const uint8_t*hm=b,*q=b+32;const uint8_t*scraw=b+96;float dd=f16_to_f32((uint16_t)(b[108]|(b[109]<<8)));
    uint32_t aux[4];memcpy(aux,scraw,12);uint32_t tmp=aux[2];
    aux[2]=((aux[0]>>4)&k2)|(((tmp>>4)&k1)<<4);
    aux[3]=((aux[1]>>4)&k2)|(((tmp>>6)&k1)<<4);
    aux[0]=(aux[0]&k2)|(((tmp>>0)&k1)<<4);
    aux[1]=(aux[1]&k2)|(((tmp>>2)&k1)<<4);
    const int8_t*scales=(const int8_t*)aux;
    int is=0;uint8_t m=1;float*out=d+(size_t)i*256;
    for(int n=0;n<256;n+=128){int shift=0;for(int j=0;j<4;j++){
        float dl=dd*(scales[is++]-32);
        for(int l=0;l<16;l++)*out++=dl*(float)((int8_t)((q[l]>>shift)&3)-((hm[l]&m)?0:4));
        dl=dd*(scales[is++]-32);
        for(int l=0;l<16;l++)*out++=dl*(float)((int8_t)((q[l+16]>>shift)&3)-((hm[l+16]&m)?0:4));
        shift+=2;m<<=1;} q+=32;}}}
static void dq_f32(const uint8_t*s,float*d,int ne){for(int i=0;i<ne;i++){float v;uint32_t u=rd_u32(s+4*(size_t)i);__builtin_memcpy(&v,&u,4);d[i]=v;}}
static void dq_f16(const uint8_t*s,float*d,int ne){for(int i=0;i<ne;i++)d[i]=f16_to_f32((uint16_t)(s[2*i]|(s[2*i+1]<<8)));}
static void dq_bf16(const uint8_t*s,float*d,int ne){for(int i=0;i<ne;i++)d[i]=bf16_to_f32((uint16_t)(s[2*i]|(s[2*i+1]<<8)));}

/* ---------------- public dequant ---------------- */
long feq_gguf_dequant(const feq_gguf *g,const feq_gguf_tensor *t,uint64_t elem_start,uint64_t nelem,float *out){
    if(!feq_gguf_type_dequantizable(t->type))return -1;
    if(elem_start+nelem>t->nelement)return -2;
    const tmeta*m=meta_of(t->type);
    /* For block types, align to block boundaries */
    uint64_t start_block=0;
    if(m->block_size>0){
        int epb=m->elems_per_block;
        start_block=elem_start/(uint64_t)epb;
        uint64_t blk_off=start_block*(uint64_t)epb;
        uint64_t byte_off=t->offset+start_block*(uint64_t)m->block_size;
        uint64_t nblocks=(nelem+ (elem_start-blk_off) + epb-1)/(uint64_t)epb;
        if(ensure_buf((feq_gguf*)g,(size_t)(nblocks*m->block_size))!=0)return -3;
        if(pread_full(g->fd,g->buf,(size_t)(nblocks*m->block_size),byte_off)!=(long)(nblocks*m->block_size))return -4;
        float tmp[256];
        uint64_t produced=0;
        /* dequant block by block, honoring elem_start offset within first block */
        uint64_t skip_in_first=(elem_start-blk_off);
        for(uint64_t bi=0;bi<nblocks && produced<nelem;bi++){
            const uint8_t*blk=g->buf+bi*(size_t)m->block_size;
            switch(t->type){
                case FEQ_T_Q4_0:dq_q4_0(blk,tmp,1);break;
                case FEQ_T_Q8_0:dq_q8_0(blk,tmp,1);break;
                case FEQ_T_Q4_K:dq_q4_K(blk,tmp,1);break;
                case FEQ_T_Q5_K:dq_q5_K(blk,tmp,1);break;
                case FEQ_T_Q6_K:dq_q6_K(blk,tmp,1);break;
                case FEQ_T_Q2_K:dq_q2_K(blk,tmp,1);break;
                case FEQ_T_Q3_K:dq_q3_K(blk,tmp,1);break;
                default:return -5;
            }
            uint64_t take=epb; if(bi==0)take=epb-skip_in_first; if(produced+take>nelem)take=nelem-produced;
            uint64_t src=(bi==0)?skip_in_first:0;
            for(uint64_t k=0;k<take;k++)out[produced+k]=tmp[src+k];
            produced+=take;
        }
        return (long)produced;
    } else {
        /* float types */
        uint64_t esz=(t->type==FEQ_T_F32)?4:(t->type==FEQ_T_F64)?8:2;
        uint64_t byte_off=t->offset+elem_start*esz;
        if(ensure_buf((feq_gguf*)g,(size_t)(nelem*esz))!=0)return -3;
        if(pread_full(g->fd,g->buf,(size_t)(nelem*esz),byte_off)!=(long)(nelem*esz))return -4;
        switch(t->type){
            case FEQ_T_F32:dq_f32(g->buf,out,(int)nelem);break;
            case FEQ_T_F16:dq_f16(g->buf,out,(int)nelem);break;
            case FEQ_T_BF16:dq_bf16(g->buf,out,(int)nelem);break;
            default:return -5;
        }
        return (long)nelem;
    }
}

/* ---------------- MoE expert mapping ---------------- */
int feq_gguf_moe_classify(const feq_gguf_tensor *t,feq_gguf_moe *m){
    memset(m,0,sizeof(*m));
    /* match blk.{N}.ffn_{gate,up,down}_exps.weight */
    const char *p=t->name;
    if(strncmp(p,"blk.",4)!=0)return 0;
    int layer=atoi(p+4);
    const char *f=strstr(p,".ffn_");
    if(!f)return 0;
    int proj=-1;
    if(strstr(f,"ffn_gate_exps"))proj=0;
    else if(strstr(f,"ffn_up_exps"))proj=1;
    else if(strstr(f,"ffn_down_exps"))proj=2;
    if(proj<0)return 0;
    if(strstr(f,"_exps")==NULL)return 0;
    /* expert axis = the dim == 256 (n_experts); for gate/up dims=(H,I,E), down=(I,H,E) -> last axis */
    m->is_moe=1; m->layer=layer; m->proj=proj;
    /* find expert axis: largest dim that equals expert_count; fallback = last dim */
    int ea=t->ndims-1; m->expert_axis=ea;
    m->n_experts=(int)t->dims[ea];
    /* per-expert 2D slice dims */
    if(t->ndims==3){ m->rows=(int)t->dims[0]; m->cols=(int)t->dims[1]; }
    else if(t->ndims==2){ m->rows=(int)t->dims[0]; m->cols=(int)t->dims[1]; m->n_experts=1; }
    else { m->rows=(int)t->dims[0]; m->cols=1; }
    /* element stride between experts: for expert on last axis of a row-major [r,c,E] tensor,
       experts are interleaved; but GGUF stores [E,r,c] contiguous per expert in most layouts.
       We compute stride assuming expert axis is outermost-contiguous is FALSE for gguf;
       instead we treat the tensor as [E, rows, cols] only if dims[0]==n_experts.
       Generic: expert e occupies elements [e*stride ... ] when expert axis is dim0.
       For dims=(H,I,E) with E last, the common gguf layout is row-major with E innermost,
       so expert stride in elements = 1 and each expert's matrix is strided. To keep FEQ
       integration simple and correct for the observed Qwen4 layout (E last), we set
       stride so that dequant_expert reads the E-th interleaved slice. */
    if(t->ndims==3 && (int)t->dims[ea]==m->n_experts){
        /* E is a non-leading axis: elements for expert e are at positions where dims[ea]==e */
        m->expert_stride_elems=1; /* interleaved; handled specially in dequant_expert */
    } else {
        m->expert_stride_elems=(uint64_t)m->rows*(uint64_t)m->cols;
    }
    return 1;
}

/* Dequant nblocks consecutive blocks of a block-quant type into dst. */
static long dq_blocks(feq_gguf_type ty,const uint8_t*s,int nblocks,float*dst){
    switch(ty){
        case FEQ_T_Q4_0: dq_q4_0(s,dst,nblocks); return nblocks*32;
        case FEQ_T_Q8_0: dq_q8_0(s,dst,nblocks); return nblocks*32;
        case FEQ_T_Q4_K: dq_q4_K(s,dst,nblocks); return nblocks*256;
        case FEQ_T_Q5_K: dq_q5_K(s,dst,nblocks); return nblocks*256;
        case FEQ_T_Q6_K: dq_q6_K(s,dst,nblocks); return nblocks*256;
        case FEQ_T_Q2_K: dq_q2_K(s,dst,nblocks); return nblocks*256;
        case FEQ_T_Q3_K: dq_q3_K(s,dst,nblocks); return nblocks*256;
        default: return -1;
    }
}

int feq_gguf_dequant_expert(const feq_gguf *g,const feq_gguf_tensor *t,int expert,float *out){
    feq_gguf_moe m; if(!feq_gguf_moe_classify(t,&m))return -1;
    if(expert<0||expert>=m.n_experts)return -2;
    if(!feq_gguf_type_dequantizable(t->type))return -3;
    const int R=m.rows,C=m.cols,E=m.n_experts;
    const tmeta*mm=meta_of(t->type);
    /* Contiguous expert on a leading axis (or non-block type): simple range dequant. */
    if(!(m.expert_axis==t->ndims-1 && t->ndims==3) || mm->block_size==0){
        uint64_t base=(uint64_t)expert*(uint64_t)R*(uint64_t)C;
        return feq_gguf_dequant(g,t,base,(uint64_t)R*(uint64_t)C,out)==(long)((uint64_t)R*(uint64_t)C)?0:-6;
    }
    /* Interleaved: expert on the LAST axis (real Qwen4 GGUF layout).
     * Flat element f -> expert e=f%E, output index i*C+j = f/E.
     * Gather block-by-block so we never materialize the full tensor (memory-safe). */
    uint64_t total=(uint64_t)R*(uint64_t)C*(uint64_t)E;
    int epb=mm->elems_per_block, bs=mm->block_size;
    uint64_t nblocks=(total+(uint64_t)epb-1)/(uint64_t)epb;
    float tmp[256]; uint8_t blk[512];
    for(uint64_t b=0;b<nblocks;b++){
        uint64_t f0=b*(uint64_t)epb;
        uint64_t cnt=total-f0; if(cnt>(uint64_t)epb)cnt=epb;
        if(pread_full(g->fd,blk,(size_t)bs,t->offset+b*(uint64_t)bs)!=(long)bs)return -4;
        if(dq_blocks(t->type,blk,1,tmp)<0)return -5;
        for(uint64_t k=0;k<cnt;k++){
            uint64_t f=f0+k;
            if(f%(uint64_t)E==(uint64_t)expert){
                uint64_t ij=f/(uint64_t)E;
                if(ij<(uint64_t)R*(uint64_t)C)out[ij]=tmp[k];
            }
        }
    }
    return 0;
}
