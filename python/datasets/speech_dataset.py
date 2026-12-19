
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from python.preprocessing.stft import compute_stft, compute_magnitude
from python.preprocessing.mask import compute_target_mask


class SpeechDenoisingDataset(Dataset):
    def __init__(
        self,
        clean_dir,
        noisy_dir,
        normalization_file,
        segment_seconds=2.0,
        sample_rate=16000,
        random_segment=True
    ):
        self.clean_dir = Path(clean_dir)
        self.noisy_dir = Path(noisy_dir)

        self.clean_files = sorted(self.clean_dir.glob("*.wav"))
        self.noisy_files = sorted(self.noisy_dir.glob("*.wav"))

        clean_names = {p.name for p in self.clean_files}
        noisy_names = {p.name for p in self.noisy_files}

        if clean_names != noisy_names:
            raise ValueError("Clean/noisy recording pairs do not match.")

        if not self.clean_files:
            raise ValueError("No training recordings found.")

        self.noisy_file_map = {
            path.name: path for path in self.noisy_files
        }

        self.segment_samples = int(segment_seconds * sample_rate)
        self.sample_rate = sample_rate
        self.random_segment = random_segment

        with open(normalization_file, "r", encoding="utf-8") as file:
            stats = json.load(file)

        if stats["sample_rate"] != sample_rate:
            raise ValueError("Normalization sample rate mismatch.")

        self.mean = stats["mean"]
        self.std = stats["std"]

        if self.std <= 0:
            raise ValueError(
                "Normalization standard deviation must be positive."
            )

    def __len__(self):
        return len(self.clean_files)

    def __getitem__(self, index):
        clean_path = self.clean_files[index]
        noisy_path = self.noisy_file_map[clean_path.name]

        # Load paired audio.
        clean_audio, clean_sr = sf.read(
            clean_path, dtype="float32"
        )
        noisy_audio, noisy_sr = sf.read(
            noisy_path, dtype="float32"
        )

        if clean_sr != self.sample_rate or noisy_sr != self.sample_rate:
            raise ValueError(
                f"Unexpected sample rate: {clean_path.name}"
            )

        if clean_audio.ndim != 1 or noisy_audio.ndim != 1:
            raise ValueError(
                f"Expected mono audio: {clean_path.name}"
            )

        if clean_audio.shape != noisy_audio.shape:
            raise ValueError(
                f"Clean/noisy length mismatch: {clean_path.name}"
            )

        # Select or pad the same segment in both recordings.
        if len(clean_audio) < self.segment_samples:
            padding = self.segment_samples - len(clean_audio)

            clean_segment = np.pad(
                clean_audio, (0, padding), mode="constant"
            )
            noisy_segment = np.pad(
                noisy_audio, (0, padding), mode="constant"
            )

        else:
            max_start = len(clean_audio) - self.segment_samples

            if self.random_segment:
                # Random segment for training.
                start = np.random.randint(0, max_start + 1)
            else:
                # Centered segment for deterministic validation.
                start = max_start // 2

            end = start + self.segment_samples

            clean_segment = clean_audio[start:end]
            noisy_segment = noisy_audio[start:end]

        # Calculate STFT.
        clean_stft = compute_stft(clean_segment)
        noisy_stft = compute_stft(noisy_segment)

        # Extract magnitude spectra.
        clean_magnitude = compute_magnitude(clean_stft)
        noisy_magnitude = compute_magnitude(noisy_stft)

        # Generate target spectral mask.
        target_mask = compute_target_mask(
            clean_magnitude,
            noisy_magnitude
        )

        # Normalize noisy magnitude using training statistics.
        normalized_noisy = (
            noisy_magnitude - self.mean
        ) / self.std

        # Add CNN channel dimension.
        input_tensor = torch.from_numpy(
            normalized_noisy[np.newaxis, :, :].astype(np.float32)
        )

        target_tensor = torch.from_numpy(
            target_mask[np.newaxis, :, :].astype(np.float32)
        )

        return input_tensor, target_tensor
