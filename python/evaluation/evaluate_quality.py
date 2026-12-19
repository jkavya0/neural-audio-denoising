
import csv
from pathlib import Path

import numpy as np

from pystoi import stoi
from pesq import pesq

from python.preprocessing import load_audio


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLEAN_DIR = PROJECT_ROOT / "data/dataset/test/clean"
NOISY_DIR = PROJECT_ROOT / "data/dataset/test/noisy"
ENHANCED_DIR = PROJECT_ROOT / "data/evaluation/enhanced"

RESULTS_DIR = PROJECT_ROOT / "results"
OUTPUT_FILE = RESULTS_DIR / "speech_quality_metrics.csv"

SAMPLE_RATE = 16000
PESQ_MODE = "wb"


def calculate_metrics(clean, degraded):
    """Calculate STOI and wideband PESQ against a clean reference."""

    # Apply a common scale to all signals if necessary.
    # This preserves their relative amplitudes.
    scale = max(1.0, float(np.max(np.abs(clean))),
                float(np.max(np.abs(degraded))))

    clean = (clean / scale).astype(np.float64)
    degraded = (degraded / scale).astype(np.float64)

    stoi_score = stoi(
        clean,
        degraded,
        SAMPLE_RATE,
        extended=False
    )

    pesq_score = pesq(
        SAMPLE_RATE,
        clean,
        degraded,
        PESQ_MODE
    )

    return stoi_score, pesq_score


def evaluate_recording(filename):
    clean, clean_sr = load_audio(
        CLEAN_DIR / filename,
        target_sample_rate=SAMPLE_RATE
    )

    noisy, noisy_sr = load_audio(
        NOISY_DIR / filename,
        target_sample_rate=SAMPLE_RATE
    )

    enhanced, enhanced_sr = load_audio(
        ENHANCED_DIR / filename,
        target_sample_rate=SAMPLE_RATE
    )

    if not (
        clean_sr == noisy_sr == enhanced_sr == SAMPLE_RATE
    ):
        raise ValueError(f"Sample-rate mismatch: {filename}")

    if not (
        len(clean) == len(noisy) == len(enhanced)
    ):
        raise ValueError(f"Audio-length mismatch: {filename}")

    if not all(
        np.all(np.isfinite(signal))
        for signal in (clean, noisy, enhanced)
    ):
        raise ValueError(f"Non-finite audio samples: {filename}")

    noisy_stoi, noisy_pesq = calculate_metrics(clean, noisy)
    enhanced_stoi, enhanced_pesq = calculate_metrics(
        clean,
        enhanced
    )

    return {
        "filename": filename,
        "noisy_stoi": noisy_stoi,
        "enhanced_stoi": enhanced_stoi,
        "stoi_change": enhanced_stoi - noisy_stoi,
        "noisy_pesq": noisy_pesq,
        "enhanced_pesq": enhanced_pesq,
        "pesq_change": enhanced_pesq - noisy_pesq,
    }


def print_summary(results):
    metric_names = [
        "noisy_stoi",
        "enhanced_stoi",
        "stoi_change",
        "noisy_pesq",
        "enhanced_pesq",
        "pesq_change",
    ]

    print("\nAverage speech quality metrics:")

    for name in metric_names:
        values = np.array([
            row[name] for row in results
            if np.isfinite(row[name])
        ])

        if len(values):
            print(
                f"{name}: {np.mean(values):.4f} "
                f"(valid recordings: {len(values)})"
            )


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    clean_files = {p.name for p in CLEAN_DIR.glob("*.wav")}
    noisy_files = {p.name for p in NOISY_DIR.glob("*.wav")}
    enhanced_files = {p.name for p in ENHANCED_DIR.glob("*.wav")}

    if not (clean_files == noisy_files == enhanced_files):
        raise ValueError(
            "Clean, noisy and enhanced filenames do not match."
        )

    filenames = sorted(clean_files)

    if not filenames:
        raise RuntimeError("No test recordings found.")

    print("Test recordings:", len(filenames))
    print("Sampling rate:", SAMPLE_RATE)
    print("PESQ mode:", PESQ_MODE)

    results = []
    failures = []

    for index, filename in enumerate(filenames, start=1):
        try:
            results.append(evaluate_recording(filename))
        except Exception as error:
            failures.append((filename, str(error)))

        if index % 100 == 0 or index == len(filenames):
            print(f"Processed {index}/{len(filenames)}")

    fieldnames = [
        "filename",
        "noisy_stoi",
        "enhanced_stoi",
        "stoi_change",
        "noisy_pesq",
        "enhanced_pesq",
        "pesq_change",
    ]

    with open(OUTPUT_FILE, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\nEvaluation completed.")
    print("Successful recordings:", len(results))
    print("Failed recordings:", len(failures))

    if results:
        print_summary(results)

    if failures:
        print("\nFirst 10 failures:")
        for filename, error in failures[:10]:
            print(filename, ":", error)

    print("\nResults saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
