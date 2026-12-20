"""Makes the README figures: training curve and an example spectrogram.

    python scripts/plot_results.py --history docs/results/history.csv --audio docs/audio --example p232_003 --out docs/images
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2.0, "savefig.dpi": 150, "figure.facecolor": "white",
})


def training_curve(history: Path, out: Path):
    with open(history) as f:
        rows = list(csv.DictReader(f))
    ep = np.array([int(r["epoch"]) for r in rows])
    tr = np.array([float(r["train_loss"]) for r in rows])
    va = np.array([float(r["val_loss"]) for r in rows])
    lr = np.array([float(r["lr"]) for r in rows])

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(ep, tr, color=BLUE, label="Training")
    ax.plot(ep, va, color=ORANGE, label="Validation")
    best = int(np.argmin(va))
    ax.plot(ep[best], va[best], "o", color=ORANGE, ms=8, mec="white", mew=2)
    ax.annotate(f"best: epoch {ep[best]}", (ep[best], va[best]), xytext=(-10, 18),
                textcoords="offset points", ha="right", color=INK2, fontsize=9)
    for i in range(1, len(lr)):
        if lr[i] < lr[i - 1]:
            ax.axvline(ep[i] - 0.5, color=INK2, lw=1, ls="--")
            ax.text(ep[i] - 0.3, ax.get_ylim()[1] * 0.97, "learning rate halved", color=INK2, fontsize=8, va="top")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Compressed magnitude loss")
    ax.set_title("GRU training on VoiceBank+DEMAND")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "training_curve.png")
    plt.close(fig)


def spec(ax, x, fs, title, vmax):
    n, hop = 512, 128
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop] * np.hanning(n)
    S = 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)).T + 1e-7)
    t = np.arange(S.shape[1]) * hop / fs
    f = np.fft.rfftfreq(n, 1 / fs) / 1000
    m = ax.pcolormesh(t, f, S, cmap=BLUES, vmin=vmax - 75, vmax=vmax, shading="auto", rasterized=True)
    ax.set_title(title)
    ax.set_ylabel("kHz")
    ax.grid(False)
    return m


def spectrograms(audio: Path, example: str, out: Path):
    noisy, fs = sf.read(audio / f"{example}_noisy.wav")
    enh, _ = sf.read(audio / f"{example}_enhanced.wav")
    clean, _ = sf.read(audio / f"{example}_clean.wav")
    ref = np.lib.stride_tricks.sliding_window_view(noisy, 512)[::128] * np.hanning(512)
    vmax = 20 * np.log10(np.abs(np.fft.rfft(ref, axis=1)).max())
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    spec(axes[0], noisy, fs, "Noisy input", vmax)
    spec(axes[1], enh, fs, "Enhanced (GRU model)", vmax)
    m = spec(axes[2], clean, fs, "Clean reference", vmax)
    axes[2].set_xlabel("Time (s)")
    fig.colorbar(m, ax=axes, label="Level (dB)", shrink=0.8)
    fig.savefig(out / "spectrogram_example.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", type=Path, default=Path("docs/results/history.csv"))
    ap.add_argument("--audio", type=Path, default=Path("docs/audio"))
    ap.add_argument("--example", default="p232_003")
    ap.add_argument("--out", type=Path, default=Path("docs/images"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    training_curve(a.history, a.out)
    spectrograms(a.audio, a.example, a.out)
    print(f"figures written to {a.out}/")


if __name__ == "__main__":
    main()
