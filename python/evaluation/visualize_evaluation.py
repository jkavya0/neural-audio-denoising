
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import librosa
import librosa.display


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLEAN_DIR = PROJECT_ROOT / "data/dataset/test/clean"
NOISY_DIR = PROJECT_ROOT / "data/dataset/test/noisy"
ENHANCED_DIR = PROJECT_ROOT / "data/evaluation/enhanced"

OUTPUT_DIR = PROJECT_ROOT / "results/evaluation_comparisons"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 128

RECORDINGS = [
    "p257_199.wav",
    "p257_172.wav",
]


def load_recording(path):
    audio, sr = sf.read(path)

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    if sr != SAMPLE_RATE:
        raise ValueError(f"Unexpected sample rate in {path}")

    return audio.astype(np.float32)


def plot_comparison(filename):
    clean = load_recording(CLEAN_DIR / filename)
    noisy = load_recording(NOISY_DIR / filename)
    enhanced = load_recording(ENHANCED_DIR / filename)

    if not (len(clean) == len(noisy) == len(enhanced)):
        raise ValueError(f"Audio length mismatch: {filename}")

    signals = [
        ("Clean reference", clean),
        ("Noisy input", noisy),
        ("Enhanced output", enhanced),
    ]

    fig, axes = plt.subplots(
        3, 2,
        figsize=(15, 10),
        constrained_layout=True
    )

    spectrograms = []

    for row, (label, audio) in enumerate(signals):

        time = np.arange(len(audio)) / SAMPLE_RATE

        axes[row, 0].plot(time, audio)
        axes[row, 0].set_title(f"{label} — Waveform")
        axes[row, 0].set_xlabel("Time (seconds)")
        axes[row, 0].set_ylabel("Amplitude")
        axes[row, 0].grid(True, alpha=0.3)

        stft = librosa.stft(
            audio,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            window="hann"
        )

        magnitude_db = librosa.amplitude_to_db(
            np.abs(stft),
            ref=1.0
        )

        spectrograms.append(magnitude_db)

    # Use the same colour scale for all three spectrograms.
    vmin = min(np.min(s) for s in spectrograms)
    vmax = max(np.max(s) for s in spectrograms)

    for row, (label, _) in enumerate(signals):

        image = librosa.display.specshow(
            spectrograms[row],
            sr=SAMPLE_RATE,
            hop_length=HOP_LENGTH,
            x_axis="time",
            y_axis="linear",
            ax=axes[row, 1],
            vmin=vmin,
            vmax=vmax
        )

        axes[row, 1].set_title(f"{label} — Spectrogram")

    fig.colorbar(
        image,
        ax=axes[:, 1],
        format="%+2.0f dB",
        label="Magnitude (dB)"
    )

    fig.suptitle(
        f"Speech Denoising Comparison: {filename}",
        fontsize=15
    )

    output_path = OUTPUT_DIR / filename.replace(".wav", ".png")

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print("Saved:", output_path)


def main():
    for filename in RECORDINGS:
        plot_comparison(filename)


if __name__ == "__main__":
    main()
