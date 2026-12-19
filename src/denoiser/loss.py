"""Training loss.

The loss is computed on the enhanced magnitude, not on the mask. A mask error in a bin with
almost no energy doesn't matter, while the same error in a loud speech bin does. Comparing
magnitudes weighs bins by how much they actually contribute.

The magnitudes are compressed with an exponent of 0.3 first. Without compression the loss is
dominated by a few loud low-frequency bins, and quiet high-frequency speech (consonants)
gets almost no weight. Power-law compression like this is common in speech enhancement.
"""

import torch

COMPRESSION = 0.3


def compressed_magnitude_loss(mask: torch.Tensor, noisy_mag: torch.Tensor, clean_mag: torch.Tensor) -> torch.Tensor:
    enhanced = mask * noisy_mag
    eps = 1e-8
    return torch.mean(((enhanced + eps) ** COMPRESSION - (clean_mag + eps) ** COMPRESSION) ** 2)
