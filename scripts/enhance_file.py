"""Denoises a single WAV file with a trained checkpoint.

    python scripts/enhance_file.py --ckpt runs/gru/best.pt noisy.wav enhanced.wav
"""

import argparse
from pathlib import Path

import soundfile as sf

from denoiser.config import DEFAULT
from denoiser.data import load_mono
from denoiser.enhance import enhance
from denoiser.model import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    model, _ = load_checkpoint(a.ckpt)
    x = load_mono(a.input, DEFAULT.sample_rate)
    sf.write(a.output, enhance(model, x), DEFAULT.sample_rate)
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
