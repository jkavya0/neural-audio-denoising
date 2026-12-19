"""STFT and inverse STFT that frame the signal exactly like the C++ streaming code.

The C++ side uses rtdsp::StftProcessor from the realtime-audio-dsp project. It collects one
hop of new samples, then analyses the most recent n_fft samples. Before enough samples
have arrived, the missing part of the frame is zeros. So frame k covers input samples
[k*hop - (n_fft - hop), k*hop + hop). Padding the signal with n_fft - hop zeros at the
front reproduces this offline.

Both analysis and synthesis use a square-root periodic Hann window. Their product is a
Hann window, and Hann windows at 50 % overlap add up to one, so analysis followed by
synthesis gives back the input exactly.

Everything here works on torch tensors, so the same code is used for training (on batches)
and for offline inference.
"""

import math

import torch

from denoiser.config import DEFAULT, FrameConfig


def sqrt_hann(n_fft: int, device=None, dtype=torch.float32) -> torch.Tensor:
    return torch.hann_window(n_fft, periodic=True, device=device, dtype=dtype).sqrt()


def num_frames(num_samples: int, cfg: FrameConfig = DEFAULT) -> int:
    """Number of frames the streaming STFT produces for a signal of this length."""
    return num_samples // cfg.hop


def stft(x: torch.Tensor, cfg: FrameConfig = DEFAULT) -> torch.Tensor:
    """Complex STFT of x with shape (..., samples). Returns (..., frames, bins)."""
    pad = cfg.n_fft - cfg.hop
    xp = torch.nn.functional.pad(x, (pad, 0))
    frames = xp.unfold(-1, cfg.n_fft, cfg.hop)  # (..., frames, n_fft)
    frames = frames[..., : num_frames(x.shape[-1], cfg), :]
    window = sqrt_hann(cfg.n_fft, x.device, x.dtype)
    return torch.fft.rfft(frames * window, dim=-1)


def istft(spec: torch.Tensor, num_samples: int, cfg: FrameConfig = DEFAULT) -> torch.Tensor:
    """Inverse of stft(). Output is aligned with the original input (latency removed).

    Each frame is windowed again and overlap-added at its original position. Samples that
    didn't get both overlapping frames (the very end) are left as they are.
    """
    window = sqrt_hann(cfg.n_fft, spec.device, spec.real.dtype)
    frames = torch.fft.irfft(spec, n=cfg.n_fft, dim=-1) * window  # (..., frames, n_fft)
    n_frames = frames.shape[-2]
    pad = cfg.n_fft - cfg.hop
    total = (n_frames - 1) * cfg.hop + cfg.n_fft

    # Overlap-add via fold: treat the signal as one long "image" row.
    lead = frames.shape[:-2]
    flat = frames.reshape(-1, n_frames, cfg.n_fft).transpose(1, 2)  # (B, n_fft, frames)
    out = torch.nn.functional.fold(
        flat, output_size=(1, total), kernel_size=(1, cfg.n_fft), stride=(1, cfg.hop)
    ).reshape(*lead, total)

    out = out[..., pad:]  # undo the front padding
    if out.shape[-1] < num_samples:
        out = torch.nn.functional.pad(out, (0, num_samples - out.shape[-1]))
    return out[..., :num_samples]


def magnitude(spec: torch.Tensor) -> torch.Tensor:
    return spec.abs()


def check_reconstruction(num_samples: int = 16000, cfg: FrameConfig = DEFAULT) -> float:
    """Max reconstruction error over the fully covered part; used in tests."""
    x = torch.randn(num_samples, dtype=torch.float64)
    y = istft(stft(x, cfg), num_samples, cfg)
    valid = num_frames(num_samples, cfg) * cfg.hop - cfg.hop
    return float((x[:valid] - y[:valid]).abs().max()) if valid > 0 else math.nan
