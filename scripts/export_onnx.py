"""Exports the trained model to ONNX for frame-by-frame inference and checks it.

    python scripts/export_onnx.py --ckpt runs/gru/best.pt --out models/denoiser.onnx

The exported model has two inputs and two outputs:
    magnitude  (1, 1, 257)        noisy magnitude of one STFT frame
    state_in   (layers, 1, hidden) GRU state from the previous frame (zeros at the start)
    mask       (1, 1, 257)        gain per frequency bin
    state_out  (layers, 1, hidden) state to pass in with the next frame

After exporting, the script runs ONNX Runtime frame by frame on a test signal and compares
it with PyTorch on the full sequence. If the two differ by more than a tiny amount, the
export is wrong. It also writes reference input/output WAV files that the C++ test uses to
check it produces the same result.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from denoiser.config import DEFAULT
from denoiser.enhance import enhance, enhance_onnx
from denoiser.model import StreamingWrapper, load_checkpoint


def test_signal(seconds=3.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * DEFAULT.sample_rate)
    t = np.arange(n) / DEFAULT.sample_rate
    tone = 0.2 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 2 * t) > 0)
    return (tone + 0.05 * rng.standard_normal(n)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("models/denoiser.onnx"))
    ap.add_argument("--reference-input", type=Path, default=None, help="WAV used for the C++ parity check")
    args = ap.parse_args()

    model, _ = load_checkpoint(args.ckpt)
    wrapper = StreamingWrapper(model).eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    mag = torch.rand(1, 1, model.num_bins)
    state = model.initial_state(1)
    torch.onnx.export(
        wrapper,
        (mag, state),
        str(args.out),
        input_names=["magnitude", "state_in"],
        output_names=["mask", "state_out"],
        opset_version=17,
        dynamo=False,
    )

    meta = {
        "sample_rate": DEFAULT.sample_rate,
        "n_fft": DEFAULT.n_fft,
        "hop": DEFAULT.hop,
        "num_bins": model.num_bins,
        "hidden": model.hidden,
        "layers": model.layers,
        "window": "sqrt_hann_periodic",
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    import onnxruntime as ort

    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    if args.reference_input:
        x, sr = sf.read(str(args.reference_input), dtype="float32")
        if sr != DEFAULT.sample_rate:
            raise SystemExit("reference input must be 16 kHz")
    else:
        x = test_signal()
    y_torch = enhance(model, x)
    y_onnx = enhance_onnx(sess, x)
    err = float(np.max(np.abs(y_torch - y_onnx)))
    print(f"exported {args.out} ({args.out.stat().st_size / 1024:.0f} kB)")
    print(f"PyTorch (full sequence) vs ONNX Runtime (frame by frame): max difference {err:.2e}")
    if err > 1e-4:
        raise SystemExit("ONNX output does not match PyTorch")

    ref_dir = args.out.parent / "reference"
    ref_dir.mkdir(exist_ok=True)
    sf.write(ref_dir / "input.wav", x, DEFAULT.sample_rate, subtype="FLOAT")
    sf.write(ref_dir / "expected.wav", y_onnx, DEFAULT.sample_rate, subtype="FLOAT")
    print(f"reference files for the C++ check written to {ref_dir}/")


if __name__ == "__main__":
    main()
