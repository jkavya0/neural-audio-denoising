"""Evaluates the model on the test set with PESQ, STOI and SI-SDR.

    python scripts/evaluate.py --ckpt runs/gru/best.pt --data data/voicebank/test --out results

Optional: --baseline DIR with outputs of another method (same file names), e.g. the classical
Wiener filter from realtime-audio-dsp, produced by scripts/run_wiener_baseline.sh.
--save-audio N keeps the first N enhanced files as examples.

Writes results/metrics.json and results/metrics.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from denoiser.config import DEFAULT
from denoiser.data import find_pairs, load_mono
from denoiser.enhance import enhance
from denoiser.metrics import all_metrics
from denoiser.model import load_checkpoint


def summarise(rows):
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--baseline", type=Path, default=None)
    ap.add_argument("--baseline-name", default="Wiener filter (realtime-audio-dsp)")
    ap.add_argument("--limit", type=int, default=0, help="only evaluate the first N files")
    ap.add_argument("--save-audio", type=int, default=3)
    args = ap.parse_args()

    model, ckpt = load_checkpoint(args.ckpt)
    pairs = find_pairs(args.data)
    if args.limit:
        pairs = pairs[: args.limit]
    audio_dir = args.out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    results = {"noisy": [], "model": [], "baseline": []}
    for i, (noisy_path, clean_path) in enumerate(pairs):
        noisy = load_mono(noisy_path, DEFAULT.sample_rate)
        clean = load_mono(clean_path, DEFAULT.sample_rate)
        out = enhance(model, noisy)
        results["noisy"].append(all_metrics(clean, noisy))
        results["model"].append(all_metrics(clean, out))
        if args.baseline:
            base = load_mono(args.baseline / noisy_path.name, DEFAULT.sample_rate)
            results["baseline"].append(all_metrics(clean, base))
        if i < args.save_audio:
            stem = noisy_path.stem
            sf.write(audio_dir / f"{stem}_noisy.wav", noisy, DEFAULT.sample_rate)
            sf.write(audio_dir / f"{stem}_clean.wav", clean, DEFAULT.sample_rate)
            sf.write(audio_dir / f"{stem}_enhanced.wav", out, DEFAULT.sample_rate)
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(pairs)}")

    summary = {k: summarise(v) for k, v in results.items() if v}
    summary["files"] = len(pairs)
    summary["checkpoint_epoch"] = ckpt.get("epoch")
    summary["parameters"] = model.num_parameters()
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2))

    names = {"noisy": "Noisy input", "baseline": args.baseline_name, "model": "GRU mask (this project)"}
    lines = ["| Method | PESQ (WB) | STOI | SI-SDR (dB) |", "|---|---|---|---|"]
    for key in ("noisy", "baseline", "model"):
        if key in summary:
            s = summary[key]
            lines.append(f"| {names[key]} | {s['pesq']:.2f} | {s['stoi']:.3f} | {s['si_sdr']:.1f} |")
    table = "\n".join(lines)
    (args.out / "metrics.md").write_text(f"Test set: {len(pairs)} recordings\n\n{table}\n")
    print(table)


if __name__ == "__main__":
    main()
