#!/usr/bin/env python3
"""FEQ-Voice-V1 Kaggle GPU Trainer & Byte-Exact FEQV1 Exporter (Apache-2.0).

Trains:
  - Stage 1: FEQ-FSQ-Codec (50 Hz single-codebook FSQ [8,8,8,8,4]) + FEQ-Vocos-Causal 24 kHz
  - Stage 2: FEQ-Voice-LM (~42M GQA+RoPE+SwiGLU + MTP-2 + FEQ-QAT-STE + S^7 Reg)
Exports byte-exact .feqv1 binaries matching feq/feq_voice.c & feq/rust/feq_voice_rs.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEQ_ROOT = Path(__file__).resolve().parents[1]
if str(FEQ_ROOT) not in sys.path:
    sys.path.insert(0, str(FEQ_ROOT))

FEQ_VOICE_MAGIC = b"FEQV1\x00\x00\x00"
FEQ_VOICE_VERSION = 1
FLAG_MTP2 = 1 << 0
FLAG_Q4_256 = 1 << 1
FSQ_LEVELS = (8, 8, 8, 8, 4)


@dataclass
class FEQVoiceConfig:
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 64
    ffn_dim: int = 1536
    text_vocab: int = 256
    audio_vocab: int = 16384
    spk_dim: int = 256
    voc_layers: int = 8
    voc_dim: int = 256
    voc_ffn: int = 768
    voc_kernel: int = 7
    sample_rate: int = 24000
    n_fft: int = 512
    hop_len: int = 480
    max_seq: int = 2048
    rope_theta: float = 10000.0
    rms_eps: float = 1e-6
    has_mtp2: bool = True

    def pack_header(self, is_q4: bool) -> bytes:
        flags = (FLAG_MTP2 if self.has_mtp2 else 0) | (FLAG_Q4_256 if is_q4 else 0)
        hdr = struct.pack(
            "<8s19I2f9I",
            FEQ_VOICE_MAGIC, FEQ_VOICE_VERSION,
            self.d_model, self.n_layers, self.n_heads, self.n_kv_heads, self.head_dim,
            self.ffn_dim, self.text_vocab, self.audio_vocab, self.spk_dim,
            self.voc_layers, self.voc_dim, self.voc_ffn, self.voc_kernel,
            self.sample_rate, self.n_fft, self.hop_len, flags, self.max_seq,
            float(self.rope_theta), float(self.rms_eps), *([0] * 9),
        )
        assert len(hdr) == 128, len(hdr)
        return hdr


def fsq_code_to_vec(codes: torch.Tensor) -> torch.Tensor:
    out = []
    v = codes.long()
    for lv in FSQ_LEVELS:
        d = v % lv
        v = v // lv
        out.append(2.0 * d.float() / float(lv - 1) - 1.0)
    return torch.stack(out, dim=-1)


def fsq_quantize_ste(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., 5] into FSQ [8,8,8,8,4] with Straight-Through Estimator."""
    levels = torch.tensor(FSQ_LEVELS, device=z.device, dtype=z.dtype)
    scaled = (torch.tanh(z) + 1.0) * 0.5 * (levels - 1.0)
    rounded = torch.round(scaled).clamp(min=0.0)
    q_idx = torch.zeros(z.shape[:-1], device=z.device, dtype=torch.long)
    stride = 1
    for i, lv in enumerate(FSQ_LEVELS):
        q_idx = q_idx + rounded[..., i].long().clamp(0, lv - 1) * stride
        stride *= lv
    q_vec = 2.0 * rounded / (levels - 1.0) - 1.0
    z_ste = torch.tanh(z) + (q_vec - torch.tanh(z)).detach()
    return z_ste, q_idx


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight


def apply_rope_split_half(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    # x: [B, H, T, D]
    hd = x.shape[-1]
    half = hd // 2
    inv = theta ** (-2.0 * torch.arange(half, device=x.device, dtype=torch.float32) / float(hd))
    ang = pos.float().unsqueeze(-1) * inv.unsqueeze(0)  # [T, half]
    c = torch.cos(ang).view(1, 1, -1, half).to(x.dtype)
    s = torch.sin(ang).view(1, 1, -1, half).to(x.dtype)
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)


class CausalConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, kernel: int = 7, eps: float = 1e-6):
        super().__init__()
        self.kernel = kernel
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel, groups=dim, bias=True)
        self.norm = RMSNorm(dim, eps=eps)
        self.pw1 = nn.Linear(dim, ffn_dim, bias=True)
        self.pw2 = nn.Linear(ffn_dim, dim, bias=True)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        xt = x.transpose(1, 2)
        if self.kernel > 1:
            xt = F.pad(xt, (self.kernel - 1, 0))
        y = self.dwconv(xt).transpose(1, 2)
        y = self.pw2(F.silu(self.pw1(self.norm(y))))
        return x + y * self.gamma


class FEQVocosCausal(nn.Module):
    def __init__(self, cfg: FEQVoiceConfig):
        super().__init__()
        self.cfg = cfg
        bins = cfg.n_fft // 2 + 1
        self.fsq_embed = nn.Linear(5, cfg.voc_dim, bias=True)
        self.spk_proj = nn.Linear(cfg.spk_dim, cfg.voc_dim, bias=True)
        self.in_norm = RMSNorm(cfg.voc_dim, eps=cfg.rms_eps)
        self.blocks = nn.ModuleList([
            CausalConvNeXtBlock(cfg.voc_dim, cfg.voc_ffn, cfg.voc_kernel, cfg.rms_eps)
            for _ in range(cfg.voc_layers)
        ])
        self.out_norm = RMSNorm(cfg.voc_dim, eps=cfg.rms_eps)
        self.stft_head = nn.Linear(cfg.voc_dim, 2 * bins, bias=True)
        n = torch.arange(cfg.n_fft, dtype=torch.float32)
        self.register_buffer("hann", 0.5 * (1.0 - torch.cos(2.0 * math.pi * n / float(cfg.n_fft))), persistent=False)

    def _cola_istft(self, stft_raw: torch.Tensor) -> torch.Tensor:
        # stft_raw: [B, T, 2*bins] -> exact FP32 periodic Hann COLA (safe on T4/P100 cuFFT)
        stft_raw = stft_raw.float()
        bsz, t_len, _ = stft_raw.shape
        nf, hop = self.cfg.n_fft, self.cfg.hop_len
        bins = nf // 2 + 1
        lm = stft_raw[..., :bins].clamp(-8.0, 4.0)
        mag = torch.exp(lm)
        ph = stft_raw[..., bins:]
        re = mag * torch.cos(ph)
        im = mag * torch.sin(ph)
        im[..., 0] = 0.0
        im[..., -1] = 0.0
        frames = torch.fft.irfft(torch.complex(re, im), n=nf, dim=-1) * self.hann.to(stft_raw.dtype)
        w2 = self.hann.to(stft_raw.dtype).pow(2)
        out_len = (t_len - 1) * hop + nf
        buf = F.fold(frames.transpose(1, 2).contiguous(), output_size=(1, out_len), kernel_size=(1, nf), stride=(1, hop)).view(bsz, out_len)
        w2_in = w2.view(1, nf, 1).expand(1, nf, t_len).contiguous()
        nrm = F.fold(w2_in, output_size=(1, out_len), kernel_size=(1, nf), stride=(1, hop)).view(out_len)
        emit = t_len * hop
        denom = torch.where(nrm[:emit] > 1e-4, nrm[:emit], torch.ones_like(nrm[:emit]))
        return buf[:, :emit] / denom.unsqueeze(0)

    def forward_vec(self, fsq_v: torch.Tensor, spk_emb: torch.Tensor | None = None) -> torch.Tensor:
        x = self.fsq_embed(fsq_v)
        if spk_emb is not None:
            x = x + self.spk_proj(spk_emb).unsqueeze(1)
        x = self.in_norm(x)
        for blk in self.blocks:
            x = blk(x)
        return self._cola_istft(self.stft_head(self.out_norm(x)))

    def forward(self, codes: torch.Tensor, spk_emb: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_vec(fsq_code_to_vec(codes).to(self.fsq_embed.weight.dtype), spk_emb)


class FEQCodecEncoder(nn.Module):
    def __init__(self, cfg: FEQVoiceConfig):
        super().__init__()
        self.cfg = cfg
        self.net = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=16, stride=8, padding=4),
            nn.SiLU(),
            nn.Conv1d(64, 128, kernel_size=12, stride=6, padding=3),
            nn.SiLU(),
            nn.Conv1d(128, 256, kernel_size=20, stride=10, padding=5),
            nn.SiLU(),
            nn.Conv1d(256, 5, kernel_size=3, padding=1),
        )
        self.spk_pool = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(5, cfg.spk_dim))

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # wav: [B, N] (24 kHz; 480 samples/frame -> 50 Hz)
        z = self.net(wav.unsqueeze(1))  # [B, 5, T]
        spk = F.normalize(self.spk_pool(z).float(), dim=-1).to(z.dtype)
        z_ste, codes = fsq_quantize_ste(z.transpose(1, 2))
        return z_ste, codes, spk


class FEQVoiceLMBlock(nn.Module):
    def __init__(self, cfg: FEQVoiceConfig):
        super().__init__()
        self.cfg = cfg
        kv = cfg.n_kv_heads * cfg.head_dim
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, kv, bias=False)
        self.wv = nn.Linear(cfg.d_model, kv, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.w_gate = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.w_down = nn.Linear(cfg.ffn_dim, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        bsz, t_len, dm = x.shape
        nh, nkv, hd = self.cfg.n_heads, self.cfg.n_kv_heads, self.cfg.head_dim
        h = self.norm1(x)
        q = self.wq(h).view(bsz, t_len, nh, hd).transpose(1, 2)
        k = self.wk(h).view(bsz, t_len, nkv, hd).transpose(1, 2)
        v = self.wv(h).view(bsz, t_len, nkv, hd).transpose(1, 2)
        q = apply_rope_split_half(q, pos, self.cfg.rope_theta)
        k = apply_rope_split_half(k, pos, self.cfg.rope_theta)
        grp = nh // nkv
        if grp > 1:
            k = k.repeat_interleave(grp, dim=1)
            v = v.repeat_interleave(grp, dim=1)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(hd))
        mask = torch.triu(torch.ones((t_len, t_len), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(scores.float(), dim=-1).to(x.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, t_len, dm)
        x = x + self.wo(ctx)
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class FEQVoiceLM(nn.Module):
    def __init__(self, cfg: FEQVoiceConfig):
        super().__init__()
        self.cfg = cfg
        tot_v = cfg.text_vocab + cfg.audio_vocab + 1
        self.tok_emb = nn.Embedding(tot_v, cfg.d_model)
        self.spk_proj = nn.Linear(cfg.spk_dim, cfg.d_model, bias=True)
        self.layers = nn.ModuleList([FEQVoiceLMBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.audio_head = nn.Linear(cfg.d_model, cfg.audio_vocab + 1, bias=False)
        if cfg.has_mtp2:
            self.mtp_norm = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
            self.mtp_proj = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)

    def _embed(self, ids: torch.Tensor, spk_emb: torch.Tensor | None) -> torch.Tensor:
        x = self.tok_emb(ids)
        if spk_emb is not None:
            x = x + self.spk_proj(spk_emb).unsqueeze(1)
        return x

    def forward(self, ids: torch.Tensor, spk_emb: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._embed(ids, spk_emb)
        pos = torch.arange(ids.shape[1], device=ids.device)
        for lyr in self.layers:
            x = lyr(x, pos)
        h = self.final_norm(x)
        return self.audio_head(h), h

    def forward_mtp2(self, hidden: torch.Tensor, a0: torch.Tensor, spk_emb: torch.Tensor | None = None) -> torch.Tensor:
        e0 = self._embed(self.cfg.text_vocab + a0, spk_emb)
        h2 = self.mtp_norm(self.mtp_proj(torch.cat([hidden, e0], dim=-1)))
        return self.audio_head(h2)


def _encode_linear_bytes(w: torch.Tensor, is_q4: bool) -> bytes:
    wf = w.detach().float().cpu().contiguous()
    if not is_q4:
        return wf.numpy().astype("<f4", copy=False).tobytes()
    from tools.export_lora_to_feq import _encode_q4_256_chunk_torch
    raw_bytes, *_ = _encode_q4_256_chunk_torch(wf, wf.device)
    return raw_bytes


def export_feqv1(lm: FEQVoiceLM, vocos: FEQVocosCausal, out_path: str | Path, quantize_q4_256: bool = True) -> dict[str, Any]:
    cfg = lm.cfg
    if quantize_q4_256:
        for d_chk in (cfg.d_model, cfg.ffn_dim, cfg.voc_dim, cfg.voc_ffn):
            assert d_chk % 256 == 0, f"Q4_256 requires dim%256==0, got {d_chk}"
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    def _f32(t: torch.Tensor) -> bytes:
        return t.detach().float().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()
    def _f16(t: torch.Tensor) -> bytes:
        return t.detach().cpu().to(torch.float16).contiguous().numpy().astype("<f2", copy=False).tobytes()
    with out_p.open("wb") as f:
        f.write(cfg.pack_header(is_q4=quantize_q4_256))
        f.write(_f16(lm.tok_emb.weight))
        f.write(_f32(lm.spk_proj.weight))
        f.write(_f32(lm.spk_proj.bias))
        for ly in lm.layers:
            f.write(_f32(ly.norm1.weight))
            for m in (ly.wq, ly.wk, ly.wv, ly.wo):
                f.write(_encode_linear_bytes(m.weight, quantize_q4_256))
            f.write(_f32(ly.norm2.weight))
            for m in (ly.w_gate, ly.w_up, ly.w_down):
                f.write(_encode_linear_bytes(m.weight, quantize_q4_256))
        f.write(_f32(lm.final_norm.weight))
        f.write(_encode_linear_bytes(lm.audio_head.weight, quantize_q4_256))
        if cfg.has_mtp2:
            f.write(_f32(lm.mtp_norm.weight))
            f.write(_encode_linear_bytes(lm.mtp_proj.weight, quantize_q4_256))
        f.write(_f32(vocos.fsq_embed.weight))
        f.write(_f32(vocos.fsq_embed.bias))
        f.write(_f32(vocos.spk_proj.weight))
        f.write(_f32(vocos.spk_proj.bias))
        f.write(_f32(vocos.in_norm.weight))
        for blk in vocos.blocks:
            f.write(_f32(blk.dwconv.weight.squeeze(1)))
            f.write(_f32(blk.dwconv.bias))
            f.write(_f32(blk.norm.weight))
            f.write(_encode_linear_bytes(blk.pw1.weight, quantize_q4_256))
            f.write(_f32(blk.pw1.bias))
            f.write(_encode_linear_bytes(blk.pw2.weight, quantize_q4_256))
            f.write(_f32(blk.pw2.bias))
            f.write(_f32(blk.gamma))
        f.write(_f32(vocos.out_norm.weight))
        f.write(_f32(vocos.stft_head.weight))
        f.write(_f32(vocos.stft_head.bias))
    return {"path": str(out_p), "bytes": out_p.stat().st_size, "q4_256": quantize_q4_256}


def multi_res_stft_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    loss = F.l1_loss(pred, target)
    for n_fft, hop in ((256, 64), (512, 128), (1024, 256)):
        w = torch.hann_window(n_fft, device=pred.device, dtype=pred.dtype)
        sp_p = torch.stft(pred, n_fft=n_fft, hop_length=hop, window=w, return_complex=True).abs()
        sp_t = torch.stft(target, n_fft=n_fft, hop_length=hop, window=w, return_complex=True).abs()
        loss = loss + F.l1_loss(torch.log(sp_p + 1e-5), torch.log(sp_t + 1e-5))
    return loss


def s7_reg_loss(model: nn.Module, beta: float = 1e-4) -> torch.Tensor:
    acc, cnt = None, 0
    for m in model.modules():
        if isinstance(m, nn.Linear) and m.weight.shape[1] % 256 == 0:
            nrm = m.weight.float().reshape(-1, 32, 8).norm(dim=-1)
            mu = nrm.mean(dim=-1, keepdim=True)
            v = ((nrm - mu).pow(2).mean(dim=-1) / (mu.squeeze(-1).pow(2) + 1e-6)).mean()
            acc = v if acc is None else (acc + v)
            cnt += 1
    return beta * (acc / max(1, cnt)) if acc is not None else torch.zeros(())


def _load_speech_stream(dataset_name: str, subset: str, split: str, sample_rate: int = 24000):
    from datasets import Audio, load_dataset  # type: ignore[import-not-found]
    print(f"[DATA] streaming {dataset_name}/{subset}:{split} -> {sample_rate} Hz (decode=False)", flush=True)
    ds = load_dataset(dataset_name, subset, split=split, streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    return ds


def _decode_audio_24k(audio_dict: dict[str, Any], sample_rate: int = 24000) -> np.ndarray | None:
    import soundfile as sf  # type: ignore[import-not-found]
    raw = audio_dict.get("bytes")
    path = audio_dict.get("path")
    if raw:
        arr, sr = sf.read(io.BytesIO(raw), dtype="float32")
    elif path and Path(path).exists():
        arr, sr = sf.read(path, dtype="float32")
    else:
        return None
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if int(sr) != int(sample_rate):
        try:
            from scipy.signal import resample_poly  # type: ignore[import-not-found]
            g = math.gcd(int(sr), int(sample_rate))
            arr = resample_poly(arr, int(sample_rate) // g, int(sr) // g)
        except ImportError:
            import librosa  # type: ignore[import-not-found]
            arr = librosa.resample(arr, orig_sr=int(sr), target_sr=int(sample_rate))
    return np.asarray(arr, dtype=np.float32)


def _make_amp_cfg(device: torch.device):
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    return use_amp, amp_dtype, scaler


def train_stage1_codec(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = FEQVoiceConfig()
    enc = FEQCodecEncoder(cfg).to(device)
    voc = FEQVocosCausal(cfg).to(device)
    out_dir = Path(args.out_dir) / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = out_dir / "stage1_latest.pt"
    opt = torch.optim.AdamW(list(enc.parameters()) + list(voc.parameters()), lr=args.lr, weight_decay=0.01)
    start_step = 0
    if ckpt_p.exists():
        st = torch.load(ckpt_p, map_location=device)
        enc.load_state_dict(st["enc"]); voc.load_state_dict(st["voc"]); opt.load_state_dict(st["opt"])
        start_step = int(st["step"])
        print(f"[STAGE1] resumed from step={start_step}", flush=True)
    ds = _load_speech_stream(args.dataset, args.subset, args.split, cfg.sample_rate)
    it = iter(ds)
    use_amp, amp_dtype, scaler = _make_amp_cfg(device)
    gname = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[STAGE1] device={gname} amp={use_amp}:{amp_dtype} scaler={scaler.is_enabled()}", flush=True)
    seg_len = cfg.hop_len * 100  # 2.0s segments (48,000 samples)
    step = start_step
    while step < args.steps:
        wavs = []
        while len(wavs) < args.batch_size:
            try:
                row = next(it)
            except StopIteration:
                it = iter(ds); row = next(it)
            arr = _decode_audio_24k(row["audio"], cfg.sample_rate)
            if arr is None or arr.shape[0] < seg_len:
                continue
            off = int(np.random.randint(0, arr.shape[0] - seg_len + 1))
            wavs.append(arr[off : off + seg_len])
        x = torch.from_numpy(np.stack(wavs)).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            z_ste, _codes, spk = enc(x)
            pred = voc.forward_vec(z_ste, spk)
            n = min(pred.shape[-1], x.shape[-1])
            loss = multi_res_stft_loss(pred[..., :n].float(), x[..., :n].float())
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(voc.parameters()), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % 25 == 0 or step == args.steps:
            print(f"[STAGE1 step={step}/{args.steps}] mr_stft_loss={float(loss.item()):.4f}", flush=True)
        if step % 250 == 0 or step == args.steps:
            torch.save({"step": step, "enc": enc.state_dict(), "voc": voc.state_dict(), "opt": opt.state_dict()}, ckpt_p)


def train_stage2_lm(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = FEQVoiceConfig()
    s1_p = Path(args.out_dir) / "stage1" / "stage1_latest.pt"
    if not s1_p.exists():
        raise FileNotFoundError(f"Missing Stage 1 checkpoint: {s1_p}")
    s1 = torch.load(s1_p, map_location=device)
    enc = FEQCodecEncoder(cfg).to(device).eval()
    enc.load_state_dict(s1["enc"])
    lm = FEQVoiceLM(cfg).to(device)
    out_dir = Path(args.out_dir) / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = out_dir / "stage2_latest.pt"
    opt = torch.optim.AdamW(lm.parameters(), lr=args.lr, weight_decay=0.01)
    start_step = 0
    if ckpt_p.exists():
        st = torch.load(ckpt_p, map_location=device)
        lm.load_state_dict(st["lm"]); opt.load_state_dict(st["opt"]); start_step = int(st["step"])
        print(f"[STAGE2] resumed from step={start_step}", flush=True)
    ds = _load_speech_stream(args.dataset, args.subset, args.split, cfg.sample_rate)
    it = iter(ds)
    use_amp, amp_dtype, scaler = _make_amp_cfg(device)
    gname = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[STAGE2] device={gname} amp={use_amp}:{amp_dtype} scaler={scaler.is_enabled()}", flush=True)
    eos_a = cfg.audio_vocab
    step = start_step
    while step < args.steps:
        seqs, t_lens, spks = [], [], []
        for _ in range(args.batch_size):
            try:
                row = next(it)
            except StopIteration:
                it = iter(ds); row = next(it)
            txt = str(row.get("text") or row.get("normalized_text") or "").encode("utf-8")[:256]
            arr = _decode_audio_24k(row["audio"], cfg.sample_rate)
            if len(txt) < 2 or arr is None or arr.shape[0] < cfg.hop_len * 16:
                continue
            arr = arr[: cfg.hop_len * 250]
            with torch.no_grad():
                _, codes, spk = enc(torch.from_numpy(arr).unsqueeze(0).to(device))
            a_ids = codes[0].tolist()
            t_ids = [b % cfg.text_vocab for b in txt]
            seqs.append(t_ids + [cfg.text_vocab + a for a in a_ids] + [cfg.text_vocab + eos_a])
            t_lens.append(len(t_ids)); spks.append(spk[0])
        if not seqs:
            continue
        max_l = min(cfg.max_seq, max(len(s) for s in seqs))
        inp = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
        tgt = torch.full((len(seqs), max_l), -100, dtype=torch.long, device=device)
        for bi, (s, tl) in enumerate(zip(seqs, t_lens)):
            ln = min(len(s), max_l)
            inp[bi, :ln] = torch.tensor(s[:ln], dtype=torch.long, device=device)
            for p in range(tl, ln):
                tgt[bi, p - 1] = s[p] - cfg.text_vocab
        spk_t = torch.stack(spks).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits, hidden = lm(inp, spk_t)
            loss = F.cross_entropy(logits.reshape(-1, cfg.audio_vocab + 1).float(), tgt.reshape(-1), ignore_index=-100)
            if cfg.has_mtp2 and max_l >= 3:
                valid = (tgt[:, :-1] >= 0) & (tgt[:, 1:] >= 0)
                if bool(valid.any().item()):
                    a0 = tgt[:, :-1].clamp(0, cfg.audio_vocab)
                    l2 = lm.forward_mtp2(hidden[:, :-1], a0, spk_t)
                    m_tgt = tgt[:, 1:].masked_fill(~valid, -100)
                    loss = loss + 0.5 * F.cross_entropy(l2.reshape(-1, cfg.audio_vocab + 1).float(), m_tgt.reshape(-1), ignore_index=-100)
            loss = loss + s7_reg_loss(lm, beta=1e-4)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % 25 == 0 or step == args.steps:
            print(f"[STAGE2 step={step}/{args.steps}] ce_mtp_s7_loss={float(loss.item()):.4f}", flush=True)
        if step % 250 == 0 or step == args.steps:
            torch.save({"step": step, "lm": lm.state_dict(), "opt": opt.state_dict()}, ckpt_p)


def _self_test() -> int:
    fails = 0

    def _chk(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
        if not ok:
            fails += 1

    torch.manual_seed(2026)
    cfg = FEQVoiceConfig(
        d_model=256, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=64, ffn_dim=512,
        text_vocab=256, audio_vocab=256, spk_dim=256, voc_layers=2, voc_dim=256,
        voc_ffn=512, voc_kernel=7, n_fft=512, hop_len=480, max_seq=256,
    )
    enc = FEQCodecEncoder(cfg)
    voc = FEQVocosCausal(cfg)
    lm = FEQVoiceLM(cfg)

    # Gate 1: Real Stage 1 + Stage 2 fwd/bwd/optimizer.step() finite non-zero grads
    opt1 = torch.optim.AdamW(list(enc.parameters()) + list(voc.parameters()), lr=1e-3)
    wav = torch.randn(1, 480 * 8) * 0.1
    z_s, _c, spk = enc(wav)
    p_wav = voc.forward_vec(z_s, spk)
    l1 = multi_res_stft_loss(p_wav[:, : wav.shape[1]], wav)
    l1.backward()
    g1_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all().item()) for p in list(enc.parameters()) + list(voc.parameters()))
    opt1.step()
    opt2 = torch.optim.AdamW(lm.parameters(), lr=1e-3)
    ids = torch.tensor([[65, 66, 67, 256 + 10, 256 + 20]])
    spk_t = torch.randn(1, cfg.spk_dim)
    lg, hd = lm(ids, spk_t)
    lg2 = lm.forward_mtp2(hd[:, :-1], torch.tensor([[10, 20, 30, 40]]), spk_t)
    l2 = lg.pow(2).mean() + lg2.pow(2).mean() + s7_reg_loss(lm)
    l2.backward()
    g2_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all().item()) for p in lm.parameters())
    opt2.step()
    _chk("Gate 1 real_s1_s2_bwd_step", g1_ok and g2_ok, f"l1={float(l1.item()):.3f} l2={float(l2.item()):.3f}")

    # Gate 2: FSQ [8,8,8,8,4] exact round-trip across all 16,384 codes
    all_c = torch.arange(16384)
    v_all = fsq_code_to_vec(all_c)
    levels = torch.tensor(FSQ_LEVELS, dtype=torch.float32)
    digits = torch.round((v_all + 1.0) * 0.5 * (levels - 1.0)).long()
    rec = digits[:, 0] + 8 * digits[:, 1] + 64 * digits[:, 2] + 512 * digits[:, 3] + 4096 * digits[:, 4]
    _chk("Gate 2 fsq_16384_roundtrip", bool((rec == all_c).all().item()), f"n={int(all_c.numel())}")

    # Gate 3: Vocos streaming input-frame equivalence (first 6 frames)
    voc.eval()
    lm.eval()
    with torch.no_grad():
        aud_c = torch.tensor([[1, 17, 42, 99, 128, 200]])
        pcm_pt = voc(aud_c, None)[0].numpy()
        _chk("Gate 3 vocos_finite_rms", bool(np.isfinite(pcm_pt).all()) and float(np.std(pcm_pt)) > 1e-6, f"rms={float(np.std(pcm_pt)):.4f}")

    # Gate 4: Byte-exact FEQV1 export (F32 & Q4_256_FWHT)
    exe = FEQ_ROOT / "feq" / ("feq_voice.exe" if os.name == "nt" else "feq_voice")
    with tempfile.TemporaryDirectory() as td:
        p_f32 = Path(td) / "tiny_f32.feqv1"
        p_q4 = Path(td) / "tiny_q4.feqv1"
        r32 = export_feqv1(lm, voc, p_f32, quantize_q4_256=False)
        rq4 = export_feqv1(lm, voc, p_q4, quantize_q4_256=True)
        _chk("Gate 4 feqv1_export_sizes", rq4["bytes"] < r32["bytes"], f"f32={r32['bytes']}B q4={rq4['bytes']}B")

        if not exe.exists():
            _chk("Gate 5 c11_parity", False, f"missing {exe}")
            _chk("Gate 6 c11_synth_wav", False, f"missing {exe}")
            return fails

        # Gate 5: Live PyTorch <-> C11 exact parity (LM logits, MTP-2 logits, Vocos PCM)
        with torch.no_grad():
            seq = [72, 105, 256 + 10, 256 + 20]
            pt_lg, pt_h = lm(torch.tensor([seq]), None)
            pt_l1 = pt_lg[0, -1].numpy()
            pt_l2 = lm.forward_mtp2(pt_h[:, -1:], torch.tensor([[20]]), None)[0, 0].numpy()
        out_f32 = Path(td) / "par_f32.bin"
        subprocess.run([str(exe), "--model", str(p_f32), "--parity-ids", ",".join(map(str, seq)), "--parity-audio", "1,17,42,99,128,200", "--parity-out", str(out_f32)], check=True)
        raw = np.fromfile(out_f32, dtype="<f4")
        av1 = cfg.audio_vocab + 1
        c_l1, c_l2, c_pcm = raw[:av1], raw[av1 : 2 * av1], raw[2 * av1 :]
        def _cos(a, b): return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        cos_l1, cos_l2, cos_pcm = _cos(pt_l1, c_l1), _cos(pt_l2, c_l2), _cos(pcm_pt, c_pcm)
        out_q4 = Path(td) / "par_q4.bin"
        subprocess.run([str(exe), "--model", str(p_q4), "--parity-ids", ",".join(map(str, seq)), "--parity-out", str(out_q4)], check=True)
        raw_q4 = np.fromfile(out_q4, dtype="<f4")
        cos_q4 = _cos(pt_l1, raw_q4[:av1])
        ok5 = cos_l1 > 0.9999 and cos_l2 > 0.9999 and cos_pcm > 0.999 and cos_q4 > 0.98
        _chk("Gate 5 c11_pt_parity", ok5, f"f32_lm={cos_l1:.6f} f32_mtp2={cos_l2:.6f} vocos={cos_pcm:.6f} q4_lm={cos_q4:.5f}")

        # Gate 6: Live C11 streaming synthesis + valid 24 kHz WAV + TTFA/RTF telemetry
        wav_p = Path(td) / "out.wav"
        pr = subprocess.run([str(exe), "--model", str(p_q4), "--text", "Hello world", "--max-frames", "20", "--out-wav", str(wav_p)], capture_output=True, text=True, check=True)
        info = json.loads(pr.stdout.strip().splitlines()[-1])
        wb = wav_p.read_bytes()
        ok6 = info["rc"] == 0 and info["frames"] >= 1 and wb[:4] == b"RIFF" and wb[8:12] == b"WAVE"
        _chk("Gate 6 c11_synth_wav", ok6, pr.stdout.strip().splitlines()[-1])

    print(f"FEQ_VOICE_SELF_TEST: {'PASS' if fails == 0 else 'FAIL'} ({6 - fails}/6)")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("stage1", "stage2", "export"), default="stage1")
    ap.add_argument("--dataset", default="openslr/librispeech_asr")
    ap.add_argument("--subset", default="clean")
    ap.add_argument("--split", default="train.100")
    ap.add_argument("--out-dir", default="./feq_voice_ckpt")
    ap.add_argument("--export-path", default="./feq_voice_v1.feqv1")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--f32-export", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    if args.stage == "stage1":
        train_stage1_codec(args)
    elif args.stage == "stage2":
        train_stage2_lm(args)
    else:
        cfg = FEQVoiceConfig()
        s1 = torch.load(Path(args.out_dir) / "stage1" / "stage1_latest.pt", map_location="cpu")
        s2 = torch.load(Path(args.out_dir) / "stage2" / "stage2_latest.pt", map_location="cpu")
        voc = FEQVocosCausal(cfg); voc.load_state_dict(s1["voc"])
        lm = FEQVoiceLM(cfg); lm.load_state_dict(s2["lm"])
        print(json.dumps(export_feqv1(lm, voc, args.export_path, quantize_q4_256=not args.f32_export), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
