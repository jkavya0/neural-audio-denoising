"""Paired clean/noisy speech dataset and feature statistics."""

import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from denoiser import stft as S
from denoiser.config import DEFAULT, FrameConfig
from denoiser.model import LOG_EPS


def find_pairs(root: Path) -> List[Tuple[Path, Path]]:
    """Returns (noisy, clean) file pairs from root/noisy and root/clean, matched by name."""
    root = Path(root)
    clean = {p.name: p for p in (root / "clean").glob("*.wav")}
    noisy = {p.name: p for p in (root / "noisy").glob("*.wav")}
    if not clean:
        raise FileNotFoundError(f"no WAV files in {root / 'clean'}")
    missing = set(clean) ^ set(noisy)
    if missing:
        raise ValueError(f"{len(missing)} files are not paired, e.g. {sorted(missing)[:3]}")
    return [(noisy[n], clean[n]) for n in sorted(clean)]


def load_mono(path: Path, sample_rate: int) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != sample_rate:
        raise ValueError(f"{path}: expected {sample_rate} Hz, got {sr} Hz")
    return audio.mean(axis=1)


class PairedSpeechDataset(Dataset):
    """Returns fixed-length (noisy, clean) waveform segments.

    Training uses a random segment of each recording per epoch, which works as cheap data
    augmentation. Validation uses the first segment, so its loss is comparable across epochs.
    Recordings shorter than the segment are zero-padded.
    """

    def __init__(self, pairs, segment_seconds: float = 2.0, cfg: FrameConfig = DEFAULT, random_crop: bool = True):
        self.pairs = list(pairs)
        self.cfg = cfg
        self.segment = int(segment_seconds * cfg.sample_rate)
        self.random_crop = random_crop

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i):
        noisy_path, clean_path = self.pairs[i]
        noisy = load_mono(noisy_path, self.cfg.sample_rate)
        clean = load_mono(clean_path, self.cfg.sample_rate)
        n = min(len(noisy), len(clean))
        if n > self.segment:
            start = random.randint(0, n - self.segment) if self.random_crop else 0
            noisy, clean = noisy[start : start + self.segment], clean[start : start + self.segment]
        else:
            noisy = np.pad(noisy[:n], (0, self.segment - n))
            clean = np.pad(clean[:n], (0, self.segment - n))
        return torch.from_numpy(noisy.copy()), torch.from_numpy(clean.copy())


def compute_feature_stats(noisy_files, cfg: FrameConfig = DEFAULT, max_files: int = 2000):
    """Per-bin mean and std of log power over the noisy training recordings.

    Per-bin (instead of one global value) matters because speech and noise power differ a lot
    between low and high frequencies. A sample of the training set is enough for stable values.
    """
    files = list(noisy_files)
    if len(files) > max_files:
        files = random.Random(0).sample(files, max_files)
    total = torch.zeros(cfg.num_bins, dtype=torch.float64)
    total_sq = torch.zeros(cfg.num_bins, dtype=torch.float64)
    count = 0
    for f in files:
        x = torch.from_numpy(load_mono(f, cfg.sample_rate)).double()
        if len(x) < cfg.n_fft:
            continue
        mag = S.magnitude(S.stft(x, cfg))
        lp = torch.log(mag * mag + LOG_EPS)
        total += lp.sum(0)
        total_sq += (lp * lp).sum(0)
        count += lp.shape[0]
    if count == 0:
        raise ValueError("no usable audio for feature statistics")
    mean = total / count
    std = (total_sq / count - mean * mean).clamp_min(1e-12).sqrt()
    return mean.float(), std.float()
