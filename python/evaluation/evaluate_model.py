
import csv
import json
from pathlib import Path

import numpy as np
import torch

from python.models.denoising_model import DenoisingModel
from python.preprocessing import (
    load_audio,
    compute_stft,
    compute_istft,
    compute_magnitude,
    normalize_magnitude,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLEAN_DIR = PROJECT_ROOT / "data/dataset/test/clean"
NOISY_DIR = PROJECT_ROOT / "data/dataset/test/noisy"

STATS_FILE = PROJECT_ROOT / "python/models/normalization_stats.json"
CHECKPOINT_FILE = PROJECT_ROOT / "models/checkpoints/best_model.pth"

OUTPUT_DIR = PROJECT_ROOT / "data/evaluation/enhanced"
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_FILE = RESULTS_DIR / "test_set_metrics.csv"

SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 128

EPSILON = 1e-12


def calculate_snr(clean, estimated):
    """Calculate signal-to-noise ratio in dB."""
    error = clean - estimated

    signal_power = np.sum(clean ** 2)
    error_power = np.sum(error ** 2)

    return 10.0 * np.log10(
        (signal_power + EPSILON) / (error_power + EPSILON)
    )


def load_model(device):
    """Load the best trained CNN checkpoint."""
    model = DenoisingModel().to(device)

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Loaded checkpoint:", CHECKPOINT_FILE)
    print("Best epoch:", checkpoint["epoch"])
    print("Validation loss:", checkpoint["validation_loss"])

    return model


def enhance_audio(model, noisy_audio, mean, std, device):
    """Estimate a spectral mask and reconstruct enhanced audio."""

    noisy_stft = compute_stft(
        noisy_audio,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    magnitude = compute_magnitude(noisy_stft)

    normalized = normalize_magnitude(
        magnitude,
        mean,
        std
    )

    model_input = torch.from_numpy(normalized)
    model_input = model_input.unsqueeze(0).unsqueeze(0)
    model_input = model_input.to(device)

    with torch.no_grad():
        estimated_mask = model(model_input)

    estimated_mask = estimated_mask.squeeze().cpu().numpy()

    enhanced_stft = estimated_mask * noisy_stft

    enhanced_audio = compute_istft(
        enhanced_stft,
        hop_length=HOP_LENGTH,
        length=len(noisy_audio)
    )

    return enhanced_audio.astype(np.float32)


def main():
    if not CLEAN_DIR.exists() or not NOISY_DIR.exists():
        raise FileNotFoundError("Test dataset directories not found.")

    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError("Best model checkpoint not found.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(STATS_FILE, "r") as file:
        stats = json.load(file)

    mean = stats["mean"]
    std = stats["std"]

    if stats["source_split"] != "train":
        raise ValueError("Normalization statistics must come from training data.")

    if stats["feature"] != "noisy_magnitude":
        raise ValueError("Unexpected normalization feature.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    model = load_model(device)

    clean_files = sorted(CLEAN_DIR.glob("*.wav"))
    noisy_files = sorted(NOISY_DIR.glob("*.wav"))

    clean_map = {path.name: path for path in clean_files}
    noisy_map = {path.name: path for path in noisy_files}

    if clean_map.keys() != noisy_map.keys():
        raise ValueError("Clean and noisy test filenames do not match.")

    filenames = sorted(clean_map.keys())

    if not filenames:
        raise RuntimeError("No test recordings found.")

    print("Test recordings:", len(filenames))

    results = []

    for index, filename in enumerate(filenames, start=1):

        clean_audio, clean_sr = load_audio(
            clean_map[filename],
            target_sample_rate=SAMPLE_RATE
        )

        noisy_audio, noisy_sr = load_audio(
            noisy_map[filename],
            target_sample_rate=SAMPLE_RATE
        )

        if clean_sr != SAMPLE_RATE or noisy_sr != SAMPLE_RATE:
            raise ValueError(f"Unexpected sample rate: {filename}")

        if len(clean_audio) != len(noisy_audio):
            raise ValueError(
                f"Clean/noisy length mismatch: {filename}"
            )

        enhanced_audio = enhance_audio(
            model,
            noisy_audio,
            mean,
            std,
            device
        )

        if len(enhanced_audio) != len(clean_audio):
            raise ValueError(
                f"Enhanced audio length mismatch: {filename}"
            )

        input_snr = calculate_snr(
            clean_audio,
            noisy_audio
        )

        output_snr = calculate_snr(
            clean_audio,
            enhanced_audio
        )

        improvement = output_snr - input_snr

        output_path = OUTPUT_DIR / filename

        import soundfile as sf
        sf.write(
            output_path,
            enhanced_audio,
            SAMPLE_RATE,
            subtype="FLOAT"
        )

        results.append({
            "filename": filename,
            "input_snr_db": input_snr,
            "output_snr_db": output_snr,
            "snr_improvement_db": improvement,
        })

        if index % 100 == 0 or index == len(filenames):
            print(f"Evaluated {index}/{len(filenames)} recordings")

    with open(METRICS_FILE, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename",
                "input_snr_db",
                "output_snr_db",
                "snr_improvement_db",
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    input_values = np.array([
        item["input_snr_db"] for item in results
    ])

    output_values = np.array([
        item["output_snr_db"] for item in results
    ])

    improvement_values = np.array([
        item["snr_improvement_db"] for item in results
    ])

    print("\nTest-set evaluation completed.")
    print("Number of recordings:", len(results))

    print("\nAverage performance:")
    print(f"Input SNR: {np.mean(input_values):.3f} dB")
    print(f"Output SNR: {np.mean(output_values):.3f} dB")
    print(f"SNR improvement: {np.mean(improvement_values):.3f} dB")

    print("\nMedian SNR improvement:")
    print(f"{np.median(improvement_values):.3f} dB")

    print("\nRecordings with positive SNR improvement:")
    print(
        f"{np.sum(improvement_values > 0)}/{len(results)}"
    )

    print("\nEnhanced audio directory:", OUTPUT_DIR)
    print("Metrics file:", METRICS_FILE)


if __name__ == "__main__":
    main()
