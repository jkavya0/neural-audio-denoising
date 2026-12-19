"""Creates a tiny synthetic clean/noisy dataset in the same layout as VoiceBank+DEMAND.

Only used to check that the whole pipeline runs (tests, CI). The "speech" is a harmonic
signal with a gliding pitch and syllable-like on/off envelope; results on it say nothing
about real speech quality.

    python scripts/make_synthetic_dataset.py --out data/synthetic --train 40 --test 8
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

FS = 16000


def speech_like(n, rng):
    t = np.arange(n) / FS
    f0 = rng.uniform(100, 220) * (1 + 0.15 * np.sin(2 * np.pi * rng.uniform(0.3, 1.0) * t))
    phase = 2 * np.pi * np.cumsum(f0) / FS
    x = sum(np.sin(h * phase) / h for h in range(1, 25))
    env = np.zeros(n)
    pos = int(0.2 * FS)
    while pos < n:
        length = int(rng.uniform(0.12, 0.3) * FS)
        seg = np.sin(np.pi * np.linspace(0, 1, length)) * rng.uniform(0.5, 1.0)
        env[pos : pos + length] = seg[: max(0, min(length, n - pos))]
        pos += length + int(rng.uniform(0.03, 0.3) * FS)
    y = x * env
    return (0.3 * y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def make_split(root: Path, name: str, count: int, rng):
    for kind in ("clean", "noisy"):
        (root / name / kind).mkdir(parents=True, exist_ok=True)
    for i in range(count):
        n = int(rng.uniform(1.5, 3.5) * FS)
        clean = speech_like(n, rng)
        noise = rng.standard_normal(n).astype(np.float32)
        if rng.random() < 0.5:  # some pinkish noise
            noise = np.cumsum(noise) * 0.02
            noise -= np.convolve(noise, np.ones(64) / 64, mode="same")
        snr = rng.uniform(0, 15)
        p_s, p_n = np.mean(clean**2), np.mean(noise**2) + 1e-12
        noisy = clean + noise * np.sqrt(p_s / (p_n * 10 ** (snr / 10)))
        sf.write(root / name / "clean" / f"s{i:04d}.wav", clean, FS)
        sf.write(root / name / "noisy" / f"s{i:04d}.wav", noisy.astype(np.float32), FS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--train", type=int, default=40)
    ap.add_argument("--test", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    make_split(a.out, "train", a.train, rng)
    make_split(a.out, "test", a.test, rng)
    print(f"wrote {a.train} train and {a.test} test pairs to {a.out}")


if __name__ == "__main__":
    main()
