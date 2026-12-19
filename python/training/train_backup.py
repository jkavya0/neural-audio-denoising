
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from python.datasets.speech_dataset import SpeechDenoisingDataset
from python.models.denoising_model import DenoisingModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLEAN_DIR = PROJECT_ROOT / "data/dataset/train/clean"
NOISY_DIR = PROJECT_ROOT / "data/dataset/train/noisy"
STATS_FILE = PROJECT_ROOT / "python/models/normalization_stats.json"

CHECKPOINT_DIR = PROJECT_ROOT / "models/checkpoints"
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"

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

    dataset = SpeechDenoisingDataset(
        clean_dir=CLEAN_DIR,
        noisy_dir=NOISY_DIR,
        normalization_file=STATS_FILE,
        segment_seconds=2.0,
        sample_rate=16000
    )

    validation_size = int(len(dataset) * VALIDATION_RATIO)
    training_size = len(dataset) - validation_size

    training_dataset, validation_dataset = random_split(
        dataset,
        [training_size, validation_size],
        generator=torch.Generator().manual_seed(RANDOM_SEED)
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

    best_validation_loss = float("inf")

    for epoch in range(EPOCHS):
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

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Training Loss: {training_loss:.6f} "
            f"Validation Loss: {validation_loss:.6f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_loss": validation_loss,
                    "training_loss": training_loss,
                },
                BEST_MODEL_PATH
            )

            print("Best model checkpoint saved.")

    print("\nTraining completed.")
    print("Best validation loss:", best_validation_loss)
    print("Best model:", BEST_MODEL_PATH)


if __name__ == "__main__":
    main()
