"""Trains the GRU mask estimator.

    python scripts/train.py --data data/voicebank/train --out runs/gru --epochs 30

What happens:
  1. Per-bin feature statistics are computed from the noisy training audio and stored in the model.
  2. 5 % of the training recordings are held out for validation (fixed split, seed 0).
  3. Each epoch uses a random 2 s segment of every recording.
  4. The checkpoint with the lowest validation loss is saved as best.pt.
  5. A CSV with train/validation loss per epoch is written for plotting.

Runs on CPU in reasonable time; use --device cuda if you have a GPU.
"""

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from denoiser import stft as S
from denoiser.config import DEFAULT
from denoiser.data import PairedSpeechDataset, compute_feature_stats, find_pairs
from denoiser.loss import compressed_magnitude_loss
from denoiser.model import GRUMaskNet, save_checkpoint


def run_epoch(model, loader, optimizer, device, train: bool) -> float:
    model.train(train)
    total, batches = 0.0, 0
    for noisy, clean in loader:
        noisy, clean = noisy.to(device), clean.to(device)
        noisy_spec = S.stft(noisy)
        noisy_mag = S.magnitude(noisy_spec)
        clean_mag = S.magnitude(S.stft(clean))
        with torch.set_grad_enabled(train):
            mask, _ = model(noisy_mag)
            loss = compressed_magnitude_loss(mask, noisy_mag, clean_mag)
            if train:
                optimizer.zero_grad()
                loss.backward()
                # GRUs can get occasional large gradients; clipping keeps training stable.
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        total += loss.item()
        batches += 1
    return total / max(batches, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="folder with clean/ and noisy/")
    ap.add_argument("--out", type=Path, default=Path("runs/gru"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--segment", type=float, default=2.0)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    pairs = find_pairs(args.data)
    random.Random(args.seed).shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_fraction))
    val_pairs, train_pairs = pairs[:n_val], pairs[n_val:]
    print(f"{len(train_pairs)} training / {len(val_pairs)} validation recordings")

    model = GRUMaskNet(DEFAULT.num_bins, args.hidden, args.layers)
    print("computing feature statistics ...")
    mean, std = compute_feature_stats([p[0] for p in train_pairs])
    model.set_feature_stats(mean, std)
    model.to(args.device)
    print(f"model: {model.num_parameters():,} parameters")

    train_loader = DataLoader(
        PairedSpeechDataset(train_pairs, args.segment), batch_size=args.batch, shuffle=True,
        num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        PairedSpeechDataset(val_pairs, args.segment, random_crop=False), batch_size=args.batch,
        num_workers=args.workers,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Halve the learning rate when validation loss stops improving for 3 epochs.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)

    best = float("inf")
    with open(args.out / "history.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "val_loss", "lr", "seconds"])
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            tr = run_epoch(model, train_loader, optimizer, args.device, train=True)
            va = run_epoch(model, val_loader, optimizer, args.device, train=False)
            scheduler.step(va)
            lr = optimizer.param_groups[0]["lr"]
            dt = time.time() - t0
            log.writerow([epoch, f"{tr:.6f}", f"{va:.6f}", lr, f"{dt:.1f}"])
            f.flush()
            marker = ""
            if va < best:
                best = va
                save_checkpoint(args.out / "best.pt", model.cpu(), {"epoch": epoch, "val_loss": va, "args": vars(args)})
                model.to(args.device)
                marker = "  (saved)"
            print(f"epoch {epoch:3d}  train {tr:.5f}  val {va:.5f}  lr {lr:.1e}  {dt:.0f} s{marker}")

    print(f"best validation loss {best:.5f}, checkpoint: {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
