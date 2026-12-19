
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from python.datasets.speech_dataset import SpeechDenoisingDataset
from python.models.denoising_model import DenoisingModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLEAN_DIR = PROJECT_ROOT / "data/dataset/train/clean"
NOISY_DIR = PROJECT_ROOT / "data/dataset/train/noisy"
STATS_FILE = PROJECT_ROOT / "python/models/normalization_stats.json"

CHECKPOINT_DIR = PROJECT_ROOT / "models/checkpoints"
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"
LAST_CHECKPOINT_PATH = CHECKPOINT_DIR / "last_checkpoint.pth"

BATCH_SIZE = 8
EPOCHS = 20
LEARNING_RATE = 0.001
VALIDATION_RATIO = 0.1
NUM_WORKERS = 2
RANDOM_SEED = 42


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_samples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            predictions = model(inputs)
            loss = criterion(predictions, targets)

            if training:
                loss.backward()
                optimizer.step()

        batch_size = inputs.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def main():
    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("Training device:", device)

    # Create separate training and validation datasets.
    training_base = SpeechDenoisingDataset(
        clean_dir=CLEAN_DIR,
        noisy_dir=NOISY_DIR,
        normalization_file=STATS_FILE,
        segment_seconds=2.0,
        sample_rate=16000,
        random_segment=True
    )

    validation_base = SpeechDenoisingDataset(
        clean_dir=CLEAN_DIR,
        noisy_dir=NOISY_DIR,
        normalization_file=STATS_FILE,
        segment_seconds=2.0,
        sample_rate=16000,
        random_segment=False
    )

    # Reproducible train/validation split.
    generator = torch.Generator().manual_seed(RANDOM_SEED)

    indices = torch.randperm(
        len(training_base),
        generator=generator
    ).tolist()

    validation_size = int(len(indices) * VALIDATION_RATIO)

    validation_indices = indices[:validation_size]
    training_indices = indices[validation_size:]

    training_dataset = Subset(
        training_base, training_indices
    )

    validation_dataset = Subset(
        validation_base, validation_indices
    )

    print("Training recordings:", len(training_dataset))
    print("Validation recordings:", len(validation_dataset))

    pin_memory = device.type == "cuda"

    training_loader = DataLoader(
        training_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory
    )

    model = DenoisingModel().to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    best_validation_loss = float("inf")

    # Resume from the latest completed epoch, if available.
    if LAST_CHECKPOINT_PATH.exists():
        checkpoint = torch.load(
            LAST_CHECKPOINT_PATH,
            map_location=device,
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = checkpoint["epoch"]
        best_validation_loss = checkpoint["best_validation_loss"]

        print("\nResuming from latest checkpoint.")
        print("Completed epochs:", start_epoch)
        print("Next epoch:", start_epoch + 1)

    # Otherwise, resume from the previous best model.
    elif BEST_MODEL_PATH.exists():
        checkpoint = torch.load(
            BEST_MODEL_PATH,
            map_location=device,
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = checkpoint["epoch"]

        print("\nResuming from previous best model.")
        print("Previous best epoch:", start_epoch)
        print("Next epoch:", start_epoch + 1)

        # Calculate a new baseline because validation is now deterministic.
        best_validation_loss = run_epoch(
            model,
            validation_loader,
            criterion,
            device
        )

        print(
            "Baseline validation loss:",
            f"{best_validation_loss:.6f}"
        )

    else:
        print("\nNo checkpoint found. Starting from Epoch 1.")

    # Continue training.
    for epoch in range(start_epoch, EPOCHS):

        training_loss = run_epoch(
            model,
            training_loader,
            criterion,
            device,
            optimizer
        )

        validation_loss = run_epoch(
            model,
            validation_loader,
            criterion,
            device
        )

        current_epoch = epoch + 1

        print(
            f"Epoch [{current_epoch}/{EPOCHS}] "
            f"Training Loss: {training_loss:.6f} "
            f"Validation Loss: {validation_loss:.6f}"
        )

        # Save the best-performing model.
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            torch.save(
                {
                    "epoch": current_epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_loss": validation_loss,
                    "training_loss": training_loss,
                },
                BEST_MODEL_PATH
            )

            print("Best model checkpoint saved.")

        # Save the latest completed epoch.
        torch.save(
            {
                "epoch": current_epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_validation_loss": best_validation_loss,
            },
            LAST_CHECKPOINT_PATH
        )

        print("Latest checkpoint saved.")

    print("\nTraining completed.")
    print("Best validation loss:", best_validation_loss)
    print("Best model:", BEST_MODEL_PATH)
    print("Latest checkpoint:", LAST_CHECKPOINT_PATH)


if __name__ == "__main__":
    main()
