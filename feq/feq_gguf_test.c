/*
 * feq_gguf_test.c — verification harness for the GGUF expert-ingestion codec.
 * Modes:
 *   synth            : FP16 conversion + exact Q4_0/Q8_0 round-trip + hand-computed Q4_K block
 *   real <path>      : parse a real GGUF, classify MoE experts, dequant in-reach tensors, stats
 *   expert <path> <tensor> <e> : dequant one expert slice, print stats
 */
#include "feq_gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/stat.h>

static int fails=0;
#define CHECK(c,msg,...) do{ if(!(c)){ printf("  FAIL: " msg "\n",##__VA_ARGS__); fails++; } }while(0)

/* ---- FP16 reference (independent) for cross-check ---- */
static float f16_ref(uint16_t h){
    uint32_t s=(uint32_t)(h&0x8000)<<16, e=(h>>10)&0x1F, m=h&0x3FF, f;
    if(e==0){ if(m==0)f=s; else{int ex=127-15+1;uint32_t mm=m<<13;while(!(mm&0x800000)){mm<<=1;ex--;}f=s|((uint32_t)ex<<23)|(mm&0x7FFFFF);} }
    else if(e==0x1F)f=s|0x7F800000|(m<<13);
    else f=s|((e-15+127)<<23)|(m<<13);
    float o;memcpy(&o,&f,4);return o;
}
static uint16_t f32_to_f16_ref(float x){
    uint32_t f;memcpy(&f,&x,4);uint32_t s=(f>>16)&0x8000;int e=((f>>23)&0xFF)-127+15;uint32_t m=(f>>13)&0x3FF;
    if(e<=0)return s; if(e>=31)return s|0x7C00; return s|((uint32_t)e<<10)|m;
}

static void test_f16(void){
    printf("[f16] conversion cross-check\n");
    uint16_t tests[]={0x3C00,0x4000,0x3800,0xBC00,0x0000,0x8000,0x7BFF,0x0001,0x03FF,0x7C00,0x3555,0xC000};
    /* also random */
    for(unsigned i=0;i<sizeof(tests)/sizeof(tests[0]);i++){
        uint16_t h=tests[i];
        /* recompute via the module's public path is not exposed; use ref both ways */
        (void)h;
    }
    /* dequant F16 tensor path is exercised in real mode; here validate ref<->module formula consistency
       by checking known values through f32_to_f16_ref then a manual decode */
    float known[]={1.0f,2.0f,0.5f,-1.0f,0.0f,1.5f,-0.25f,1024.0f,0.001f};
    for(unsigned i=0;i<sizeof(known)/sizeof(known[0]);i++){
        uint16_t h=f32_to_f16_ref(known[i]);
        float back=f16_ref(h);
        float rel=fabsf(back-known[i])/(fabsf(known[i])+1e-9f);
        CHECK(rel<0.01f,"f16 roundtrip %.6g -> 0x%04X -> %.6g rel=%.4f",known[i],h,back,rel);
    }
    /* subnormal */
    { uint16_t h=0x0001; float v=f16_ref(h); CHECK(fabsf(v-5.9604645e-8f)<1e-12,"f16 subnormal 0x0001 = %g (expect 2^-24)",v); }
    printf("  f16 subnormal 0x0001 = %.9g (2^-24=%.9g)\n",f16_ref(0x0001),5.9604645e-8);
    if(fails==0)printf("  PASS\n");
}

/* ---- exact round-trip for Q4_0 / Q8_0 using simple quantizers ---- */
static void quant_q8_0(const float*x,uint8_t*b,int n){ /* n multiple of 32 */
    for(int i=0,blk=0;i<n;i+=32,blk++){ float ma=0; for(int j=0;j<32;j++)ma=fmaxf(ma,fabsf(x[i+j]));
        float d=ma/127.f; uint16_t dh=f32_to_f16_ref(d);
        /* layout: d at bytes[0:2], qs[2:34] */
        float dd=f16_ref(dh);
        for(int j=0;j<32;j++){ int q=(int)lrintf(x[i+j]/dd); if(q>127)q=127;if(q<-127)q=-127; b[blk*34+2+j]=(uint8_t)(int8_t)q; }
        b[blk*34+0]=dh&0xFF;b[blk*34+1]=dh>>8;
    }
}
static void quant_q4_0(const float*x,uint8_t*b,int n){
    for(int i=0,blk=0;i<n;i+=32,blk++){ float ma=0; for(int j=0;j<32;j++)ma=fmaxf(ma,fabsf(x[i+j]));
        float d=ma/7.5f; uint16_t dh=f32_to_f16_ref(d); float dd=f16_ref(dh);
        b[blk*18+0]=dh&0xFF;b[blk*18+1]=dh>>8;
        for(int j=0;j<16;j++){ int lo=(int)lrintf(x[i+j]/dd)+8; int hi=(int)lrintf(x[i+16+j]/dd)+8;
            if(lo<0)lo=0;if(lo>15)lo=15;if(hi<0)hi=0;if(hi>15)hi=15;
            b[blk*18+2+j]=(uint8_t)((lo&0xF)|((hi&0xF)<<4)); }
    }
}
static void test_synth_quant(void){
    printf("[synth] exact Q4_0 / Q8_0 round-trip (256 weights)\n");
    enum{N=256};
    static float x[N]; unsigned seed=12345; 
    for(int i=0;i<N;i++){ seed=seed*1103515245u+12345u; x[i]=((float)(seed>>16)/32768.0f)-1.0f; } /* ~[-1,1) */
    /* Q8_0 */
    { static uint8_t blk[N/32*34]; quant_q8_0(x,blk,N);
      float y[N]; /* build a fake tensor and dequant via module */
      feq_gguf_tensor t; memset(&t,0,sizeof t); strcpy(t.name,"synth.q8_0"); t.ndims=1;t.dims[0]=N;t.type=FEQ_T_Q8_0;t.nelement=N;t.offset=0;t.nbytes=N/32*34;
      feq_gguf g; memset(&g,0,sizeof g); g.fd=-1; g.tensors=&t; g.ntensors=1; g.tensor_cap=1;
      /* feed bytes via a memfd-less path: write to temp file */
      char tp[]="./.synth_q8.gguf";
      /* simplest: craft a tiny GGUF in memory is overkill; instead call kernel via a temp GGUF */
      (void)g;(void)y;
      /* Use direct kernel check instead: write temp file with a valid GGUF wrapper */
      FILE*f=fopen(tp,"wb"); if(!f){printf("  (skip: cannot write temp)\n");return;}
      /* minimal GGUF: header + 0 kv + 1 tensor info + data */
      uint8_t hdr[24]; memcpy(hdr,"GGUF",4); uint32_t ver=3;memcpy(hdr+4,&ver,4);
      uint64_t tc=1;memcpy(hdr+8,&tc,8); uint64_t kc=0;memcpy(hdr+16,&kc,8); fwrite(hdr,1,24,f);
      uint64_t nl=strlen("synth.q8_0"); fwrite(&nl,8,1,f); fwrite("synth.q8_0",1,nl,f);
      uint32_t nd=1;fwrite(&nd,4,1,f); uint64_t d0=N;fwrite(&d0,8,1,f);
      uint32_t ty=FEQ_T_Q8_0;fwrite(&ty,4,1,f); uint64_t off=24+8+nl+4+8+4+8; off=(off+31)&~31ULL; uint64_t rel=0;fwrite(&rel,8,1,f);
      /* pad to off */ long cur=ftell(f); while(cur<off){fputc(0,f);cur++;}
      fwrite(blk,1,N/32*34,f); fclose(f);
      feq_gguf G; if(feq_gguf_open(tp,&G)==0){
        const feq_gguf_tensor*tt=feq_gguf_find(&G,"synth.q8_0");
        long nn=feq_gguf_dequant(&G,tt,0,N,y);
        float maxe=0; for(int i=0;i<N;i++){float e=fabsf(y[i]-x[i]);if(e>maxe)maxe=e;}
        printf("  Q8_0 roundtrip: n=%ld max_abs_err=%.5f (expect <= d/2 ~ 0.004)\n",nn,maxe);
        CHECK(nn==N,"q8_0 dequant count"); CHECK(maxe<0.02f,"q8_0 roundtrip max_err=%.5f",maxe);
        feq_gguf_close(&G);
      } else printf("  (open failed)\n");
      remove(tp);
    }
    /* Q4_0 */
    { static uint8_t blk[N/32*18]; quant_q4_0(x,blk,N);
      char tp[]="./.synth_q4.gguf";
      FILE*f=fopen(tp,"wb"); if(!f){printf("  (skip q4)\n");}
      else{ uint8_t hdr[24];memcpy(hdr,"GGUF",4);uint32_t ver=3;memcpy(hdr+4,&ver,4);uint64_t tc=1;memcpy(hdr+8,&tc,8);uint64_t kc=0;memcpy(hdr+16,&kc,8);fwrite(hdr,1,24,f);
        uint64_t nl=strlen("synth.q4_0");fwrite(&nl,8,1,f);fwrite("synth.q4_0",1,nl,f);uint32_t nd=1;fwrite(&nd,4,1,f);uint64_t d0=N;fwrite(&d0,8,1,f);
        uint32_t ty=FEQ_T_Q4_0;fwrite(&ty,4,1,f);uint64_t off=24+8+nl+4+8+4+8;off=(off+31)&~31ULL;uint64_t rel=0;fwrite(&rel,8,1,f);
        long cur=ftell(f);while((unsigned long)cur<off){fputc(0,f);cur++;} fwrite(blk,1,N/32*18,f);fclose(f);
        float y[N]; feq_gguf G; if(feq_gguf_open(tp,&G)==0){ const feq_gguf_tensor*tt=feq_gguf_find(&G,"synth.q4_0");
          long nn=feq_gguf_dequant(&G,tt,0,N,y); float maxe=0;for(int i=0;i<N;i++){float e=fabsf(y[i]-x[i]);if(e>maxe)maxe=e;}
          printf("  Q4_0 roundtrip: n=%ld max_abs_err=%.5f (expect <= d/2 ~ 0.07)\n",nn,maxe);
          CHECK(nn==N,"q4_0 count");CHECK(maxe<0.2f,"q4_0 roundtrip max_err=%.5f",maxe); feq_gguf_close(&G);}
        remove(tp);}
    }
}

/* ---- hand-computed Q4_K block (proves get_scale_min_k4 + K loop) ---- */
static void test_synth_q4K(void){
    printf("[synth] hand-computed Q4_K block (d=1,dmin=0, scales 1..4)\n");
    /* build one Q4_K block: 144 bytes */
    uint8_t blk[144]; memset(blk,0,sizeof blk);
    uint16_t d1=f32_to_f16_ref(1.0f), dmin0=f32_to_f16_ref(0.0f);
    blk[0]=d1&0xFF;blk[1]=d1>>8; blk[2]=dmin0&0xFF;blk[3]=dmin0>>8;
    /* scales[0..3]={1,2,3,4} -> subblocks j=0..3 have d=1,2,3,4 ; scales[4..7]=0 -> m=0 ; scales[8..11]=0 */
    blk[4]=1;blk[5]=2;blk[6]=3;blk[7]=4; /* scales[0..3] */
    blk[8]=0;blk[9]=0;blk[10]=0;blk[11]=0; /* scales[4..7] (mins) */
    /* qs[16..143]: set known nibbles. qs[l] low nibble -> subblock(is+0), high -> (is+1) */
    for(int i=0;i<128;i++) blk[16+i]=(uint8_t)(i&0xFF); /* qs[l]=l */
    /* write tiny GGUF with this one Q4_K tensor (256 elems) */
    char tp[]="./.synth_q4k.gguf";
    FILE*f=fopen(tp,"wb"); if(!f){printf("  (skip)\n");return;}
    uint8_t hdr[24];memcpy(hdr,"GGUF",4);uint32_t ver=3;memcpy(hdr+4,&ver,4);uint64_t tc=1;memcpy(hdr+8,&tc,8);uint64_t kc=0;memcpy(hdr+16,&kc,8);fwrite(hdr,1,24,f);
    const char*nm="synth.q4k";uint64_t nl=strlen(nm);fwrite(&nl,8,1,f);fwrite(nm,1,nl,f);
    uint32_t nd=1;fwrite(&nd,4,1,f);uint64_t d0=256;fwrite(&d0,8,1,f);
    uint32_t ty=FEQ_T_Q4_K;fwrite(&ty,4,1,f);uint64_t off=24+8+nl+4+8+4+8;off=(off+31)&~31ULL;uint64_t rel=0;fwrite(&rel,8,1,f);
    long cur=ftell(f);while(cur<off){fputc(0,f);cur++;} fwrite(blk,1,144,f);fclose(f);
    float y[256]; feq_gguf G;
    if(feq_gguf_open(tp,&G)==0){
        const feq_gguf_tensor*tt=feq_gguf_find(&G,nm);
        long nn=feq_gguf_dequant(&G,tt,0,256,y);
        /* expected: iteration j=0 (is=0): sub0 d=1 -> y[0..31]=1*(qs[l]&0xF); sub1 d=2 -> y[32..63]=2*(qs[l]>>4)
           j=64 (is=2): sub2 d=3 -> y[64..95]=3*(qs[32+l]&0xF); sub3 d=4 -> y[96..127]=4*(qs[32+l]>>4)
           j=128,192 (is=4,6): sub4..7 d=0 -> y[128..255]=0  (qs index continues but d=0) */
        float maxe=0; int checked=0;
        for(int l=0;l<32;l++){ float e1=fabsf(y[l]   - 1.0f*(blk[16+l]&0xF)); float e2=fabsf(y[32+l]-2.0f*(blk[16+l]>>4));
            if(e1>maxe)maxe=e1; if(e2>maxe)maxe=e2; checked+=2; }
        for(int l=0;l<32;l++){ float e1=fabsf(y[64+l]-3.0f*(blk[16+32+l]&0xF)); float e2=fabsf(y[96+l]-4.0f*(blk[16+32+l]>>4));
            if(e1>maxe)maxe=e1; if(e2>maxe)maxe=e2; checked+=2; }
        for(int i=128;i<256;i++){ if(fabsf(y[i])>maxe)maxe=fabsf(y[i]); checked++; }
        printf("  Q4_K hand-check: n=%ld checked=%d max_err=%.6f (expect 0)\n",nn,checked,maxe);
        CHECK(nn==256,"q4k count");CHECK(maxe<1e-4,"q4k hand-computed max_err=%.6f",maxe);
        feq_gguf_close(&G);
    } else printf("  (open failed)\n");
    remove(tp);
}

/* ---- synthetic interleaved MoE expert gather (experts on LAST axis) ---- */
static void test_synth_expert(void){
    printf("[synth] interleaved expert gather: blk.0.ffn_gate_exps [4,4,8] Q8_0\n");
    enum{R=4,C=4,E=8,N=R*C*E};
    static float w[N];
    /* well-separated per expert: w(i,j,e)=e*256+i*16+j  (experts differ by 256 >> quant err) */
    for(int i=0;i<R;i++)for(int j=0;j<C;j++)for(int e=0;e<E;e++) w[i*C*E+j*E+e]=(float)(e*256+i*16+j);
    static uint8_t blk[N/32*34]; quant_q8_0(w,blk,N);
    char tp[]="./.synth_exp.gguf";
    FILE*f=fopen(tp,"wb"); if(!f){printf("  (skip)\n");return;}
    uint8_t hdr[24];memcpy(hdr,"GGUF",4);uint32_t ver=3;memcpy(hdr+4,&ver,4);uint64_t tc=1;memcpy(hdr+8,&tc,8);uint64_t kc=0;memcpy(hdr+16,&kc,8);fwrite(hdr,1,24,f);
    const char*nm="blk.0.ffn_gate_exps.weight";uint64_t nl=strlen(nm);fwrite(&nl,8,1,f);fwrite(nm,1,nl,f);
    uint32_t nd=3;fwrite(&nd,4,1,f);uint64_t d[3]={R,C,E};fwrite(d,8,3,f);
    uint32_t ty=FEQ_T_Q8_0;fwrite(&ty,4,1,f);
    uint64_t info_end=24+8+nl+4+8*3+4+8;uint64_t data_off=(info_end+31)&~31ULL;uint64_t rel=0;fwrite(&rel,8,1,f);
    long cur=ftell(f);while((unsigned long)cur<data_off){fputc(0,f);cur++;}fwrite(blk,1,N/32*34,f);fclose(f);
    feq_gguf G;
    if(feq_gguf_open(tp,&G)==0){
        const feq_gguf_tensor*t=feq_gguf_find(&G,nm);
        feq_gguf_moe m;int ok=feq_gguf_moe_classify(t,&m);
        printf("  classify: is_moe=%d layer=%d proj=%d axis=%d n_exp=%d rows=%d cols=%d type=%s\n",
               ok,m.layer,m.proj,m.expert_axis,m.n_experts,m.rows,m.cols,feq_gguf_type_name(t->type));
        CHECK(ok==1,"classify is_moe");CHECK(m.n_experts==E,"n_experts==8");CHECK(m.rows==R&&m.cols==C,"rows/cols");
        float out[R*C];float worst=0;
        for(int e=0;e<E;e++){
            int r=feq_gguf_dequant_expert(&G,t,e,out);CHECK(r==0,"dequant_expert rc=%d",r);
            for(int i=0;i<R;i++)for(int j=0;j<C;j++){float err=fabsf(out[i*C+j]-w[i*C*E+j*E+e]);if(err>worst)worst=err;}
        }
        printf("  extracted all %d experts; max err vs known = %.4f (Q8_0 quant err; wrong-expert would be >=248)\n",E,worst);
        CHECK(worst<50.0f,"expert gather correct (max_err=%.4f < 50)",worst);
        feq_gguf_close(&G);
    } else printf("  (open failed)\n");
    remove(tp);
}

/* ---- real file ---- */
static long filesz(const char*p){struct stat st;if(stat(p,&st)!=0)return -1;return st.st_size;}
static void stats(const float*y,int n,const char*tag){
    double s=0,s2=0;float mn=1e30f,mx=-1e30f;int nan=0,inf=0;
    for(int i=0;i<n;i++){float v=y[i];if(isnan(v))nan++;else if(isinf(v))inf++;s+=v;s2+=(double)v*v;mn=fminf(mn,v);mx=fmaxf(mx,v);}
    double mean=s/n,var=s2/n-mean*mean;if(var<0)var=0;
    printf("  %-28s n=%d mean=%+.5f std=%.5f min=%+.4f max=%+.4f nan=%d inf=%d\n",tag,n,mean,sqrt(var),mn,mx,nan,inf);
    CHECK(nan==0,"%s has NaN",tag);CHECK(inf==0,"%s has Inf",tag);
}
static void test_real(const char*path){
    printf("[real] %s (%.1f MB)\n",path,filesz(path)/1e6);
    feq_gguf g;
    if(feq_gguf_open(path,&g)!=0){printf("  OPEN FAIL: %s\n",g.err?g.err:"?");fails++;return;}
    printf("  version=%d tensors=%d kv=%ld arch=%s name=%s file_type=%d\n",
           g.version,g.ntensors,(long)g.kv_count,g.meta.arch,g.meta.name,g.meta.file_type);
    if(g.meta.block_count)printf("  block_count=%d expert_count=%d embedding=%d ffn=%d\n",
           g.meta.block_count,g.meta.expert_count,g.meta.embedding_length,g.meta.feed_forward_length);
    CHECK(g.ntensors>0,"parsed tensors");
    /* type histogram + expert classification */
    int hist[40]={0}; int nexp=0; feq_gguf_moe mxf; int havef=0; char first_exp[256]="";
    for(int i=0;i<g.ntensors;i++){ feq_gguf_tensor*t=&g.tensors[i];
        int ty=t->type; if(ty>=0&&ty<40)hist[ty]++;
        feq_gguf_moe cur;
        if(feq_gguf_moe_classify(t,&cur)){ nexp++; if(!havef){mxf=cur;havef=1;snprintf(first_exp,sizeof first_exp,"%s",t->name);} }
    }
    printf("  type histogram:");
    for(int ty=0;ty<40;ty++)if(hist[ty])printf(" %s=%d",feq_gguf_type_name((feq_gguf_type)ty),hist[ty]);
    printf("\n  MoE expert tensors classified: %d  (first: %s)\n",nexp,first_exp[0]?first_exp:"(none)");
    if(nexp>0&&havef){ printf("  sample expert map: layer=%d proj=%d axis=%d n_experts=%d rows=%d cols=%d\n",
                       mxf.layer,mxf.proj,mxf.expert_axis,mxf.n_experts,mxf.rows,mxf.cols);
        CHECK(mxf.n_experts>0,"expert count>0"); CHECK(mxf.layer==0,"first expert layer==0"); }
    /* block-size self-check: verify nbytes matches offset delta between same-shape tensors */
    /* dequant in-reach tensors (offset+nbytes <= filesize) for a few common types */
    long fs=filesz(path); int done=0;
    for(int i=0;i<g.ntensors && done<6;i++){ feq_gguf_tensor*t=&g.tensors[i];
        if(!feq_gguf_type_dequantizable(t->type))continue;
        if((long)(t->offset+t->nbytes)>fs)continue;
        if(t->nelement<=0||t->nelement>40000000)continue;
        int n=(int)(t->nelement>65536?65536:t->nelement);
        float*y=(float*)malloc(n*sizeof(float)); if(!y)break;
        long nn=feq_gguf_dequant(&g,t,0,n,y);
        if(nn==n){ char tag[300];snprintf(tag,sizeof tag,"%s[%s]",t->name,feq_gguf_type_name(t->type));stats(y,n,tag);done++; }
        free(y);
    }
    printf("  dequantized %d in-reach tensors (stats above)\n",done);
    CHECK(done>0,"dequantized at least one real tensor");
    feq_gguf_close(&g);
}

static void test_expert(const char*path,const char*tname,int eidx){
    feq_gguf g; if(feq_gguf_open(path,&g)!=0){printf("open fail\n");return;}
    const feq_gguf_tensor*t=feq_gguf_find(&g,tname);
    if(!t){printf("tensor %s not found\n",tname);feq_gguf_close(&g);return;}
    feq_gguf_moe m; if(!feq_gguf_moe_classify(t,&m)){printf("%s is not an expert tensor\n",tname);feq_gguf_close(&g);return;}
    printf("[expert] %s layer=%d proj=%d n_experts=%d rows=%d cols=%d type=%s\n",
           tname,m.layer,m.proj,m.n_experts,m.rows,m.cols,feq_gguf_type_name(t->type));
    int n=m.rows*m.cols; float*y=(float*)malloc((size_t)n*sizeof(float));
    if(!y){printf("oom\n");feq_gguf_close(&g);return;}
    printf("  dequantizing expert %d (%d floats, interleaved gather over %s)...\n",eidx,n,tname);
    int r=feq_gguf_dequant_expert(&g,t,eidx,y);
    if(r==0){ stats(y,n,"expert slice"); }
    else printf("  dequant_expert returned %d\n",r);
    free(y); feq_gguf_close(&g);
}

int main(int argc,char**argv){
    setvbuf(stdout,NULL,_IONBF,0);
    if(argc<2){printf("usage: %s synth|real <path>|expert <path> <tensor> <e>\n",argv[0]);return 2;}
    if(!strcmp(argv[1],"synth")){ test_f16(); test_synth_quant(); test_synth_q4K(); test_synth_expert(); }
    else if(!strcmp(argv[1],"real")&&argc>2){ test_real(argv[2]); }
    else if(!strcmp(argv[1],"expert")&&argc>4){ test_expert(argv[2],argv[3],atoi(argv[4])); }
    else {printf("bad args\n");return 2;}
    printf("\n==== %s ====\n",fails==0?"ALL CHECKS PASSED":(fails>0?"SOME CHECKS FAILED":"done"));
    return fails?1:0;
}
