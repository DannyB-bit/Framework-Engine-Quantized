//! Safe RAII Rust bindings for the FEQ-Voice-V1 C11 streaming TTS engine.

use std::ffi::{c_char, c_void, CString};
use std::path::Path;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FeqVoiceHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub d_model: u32,
    pub n_layers: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub ffn_dim: u32,
    pub text_vocab: u32,
    pub audio_vocab: u32,
    pub spk_dim: u32,
    pub voc_layers: u32,
    pub voc_dim: u32,
    pub voc_ffn: u32,
    pub voc_kernel: u32,
    pub sample_rate: u32,
    pub n_fft: u32,
    pub hop_len: u32,
    pub flags: u32,
    pub max_seq: u32,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub reserved: [u32; 9],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FeqVoiceStats {
    pub ttfa_ms: f64,
    pub total_ms: f64,
    pub audio_s: f64,
    pub rtf: f64,
    pub frames: u32,
    pub mtp2_accepted: u32,
}

#[repr(C)]
struct FeqVoiceCtx {
    _private: [u8; 0],
}

type PcmCb = extern "C" fn(pcm: *const f32, n_samples: usize, user: *mut c_void) -> i32;

extern "C" {
    fn feq_voice_load(path: *const c_char, num_threads: i32) -> *mut FeqVoiceCtx;
    fn feq_voice_free(ctx: *mut FeqVoiceCtx);
    fn feq_voice_get_header(ctx: *const FeqVoiceCtx) -> *const FeqVoiceHeader;
    fn feq_voice_reset(ctx: *mut FeqVoiceCtx);
    fn feq_voice_set_speaker(ctx: *mut FeqVoiceCtx, spk_emb: *const f32) -> i32;
    fn feq_voice_vocode_frame(ctx: *mut FeqVoiceCtx, code: u32, pcm_out: *mut f32) -> i32;
    fn feq_voice_synth_stream(
        ctx: *mut FeqVoiceCtx,
        text_utf8: *const c_char,
        max_frames: u32,
        temp: f32,
        top_k: u32,
        use_mtp2: i32,
        seed: u64,
        cb: Option<PcmCb>,
        user: *mut c_void,
        stats_out: *mut FeqVoiceStats,
    ) -> i32;
    fn feq_voice_write_wav(path: *const c_char, pcm: *const f32, n_samples: usize, sr: u32) -> i32;
}

pub struct FeqVoice {
    raw: *mut FeqVoiceCtx,
}

unsafe impl Send for FeqVoice {}

impl Drop for FeqVoice {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { feq_voice_free(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

impl FeqVoice {
    pub fn load<P: AsRef<Path>>(path: P, num_threads: i32) -> Result<Self, String> {
        let s = path.as_ref().to_str().ok_or("non-UTF8 path")?;
        let c = CString::new(s).map_err(|_| "interior NUL in path")?;
        let raw = unsafe { feq_voice_load(c.as_ptr(), num_threads) };
        if raw.is_null() {
            return Err(format!("failed to load FEQV1 model: {s}"));
        }
        Ok(Self { raw })
    }

    pub fn header(&self) -> FeqVoiceHeader {
        unsafe { *feq_voice_get_header(self.raw) }
    }

    pub fn reset(&mut self) {
        unsafe { feq_voice_reset(self.raw) };
    }

    pub fn set_speaker(&mut self, spk: Option<&[f32]>) -> Result<(), i32> {
        let ptr = match spk {
            Some(s) => {
                if s.len() != self.header().spk_dim as usize {
                    return Err(-2);
                }
                s.as_ptr()
            }
            None => std::ptr::null(),
        };
        let rc = unsafe { feq_voice_set_speaker(self.raw, ptr) };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }

    pub fn vocode_frame(&mut self, code: u32) -> Result<Vec<f32>, i32> {
        let hop = self.header().hop_len as usize;
        let mut out = vec![0.0f32; hop];
        let rc = unsafe { feq_voice_vocode_frame(self.raw, code, out.as_mut_ptr()) };
        if rc == 0 { Ok(out) } else { Err(rc) }
    }

    pub fn synth_stream<F: FnMut(&[f32]) -> bool>(
        &mut self,
        text: &str,
        max_frames: u32,
        temp: f32,
        top_k: u32,
        use_mtp2: bool,
        seed: u64,
        mut on_chunk: F,
    ) -> Result<FeqVoiceStats, i32> {
        extern "C" fn tramp<F: FnMut(&[f32]) -> bool>(
            pcm: *const f32, n: usize, user: *mut c_void,
        ) -> i32 {
            let f = unsafe { &mut *(user as *mut F) };
            let sl = unsafe { std::slice::from_raw_parts(pcm, n) };
            if f(sl) { 0 } else { 1 }
        }
        let ct = CString::new(text).map_err(|_| -3)?;
        let mut stats = FeqVoiceStats::default();
        let rc = unsafe {
            feq_voice_synth_stream(
                self.raw, ct.as_ptr(), max_frames, temp, top_k,
                if use_mtp2 { 1 } else { 0 }, seed,
                Some(tramp::<F>), (&mut on_chunk as *mut F) as *mut c_void,
                &mut stats,
            )
        };
        if rc == 0 { Ok(stats) } else { Err(rc) }
    }

    pub fn write_wav<P: AsRef<Path>>(path: P, pcm: &[f32], sample_rate: u32) -> Result<(), i32> {
        let s = path.as_ref().to_str().ok_or(-1)?;
        let c = CString::new(s).map_err(|_| -1)?;
        let rc = unsafe { feq_voice_write_wav(c.as_ptr(), pcm.as_ptr(), pcm.len(), sample_rate) };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_size_is_128() {
        assert_eq!(std::mem::size_of::<FeqVoiceHeader>(), 128);
    }

    #[test]
    fn load_missing_fails_closed() {
        assert!(FeqVoice::load("__does_not_exist__.feqv1", 1).is_err());
    }

    #[test]
    fn stream_synth_if_model_provided() {
        let Ok(model) = std::env::var("FEQ_VOICE_TEST_MODEL") else { return };
        let mut v = FeqVoice::load(&model, 1).expect("load test FEQV1");
        let h = v.header();
        assert_eq!(&h.magic[..5], b"FEQV1");
        let mut samples = Vec::new();
        let st = v.synth_stream("Hi", 6, 0.7, 8, true, 7, |c| { samples.extend_from_slice(c); true }).expect("synth");
        assert!(st.frames >= 1 && !samples.is_empty());
        assert!(samples.iter().all(|x| x.is_finite()));
    }
}
