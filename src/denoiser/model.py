"""Causal GRU spectral mask estimator.

For every STFT frame the network gets the noisy magnitude spectrum and returns one gain
between 0 and 1 per frequency bin. The enhanced spectrum is mask * noisy spectrum, keeping
the noisy phase. At 16 kHz with 512-point frames, magnitude carries most of what matters
for speech quality, so this simple approach works well.

Why a GRU: it processes frames one at a time and carries a hidden state forward. That makes
the model causal by construction (it never looks at future frames), and in real time we can
run it frame by frame, passing the state from one call to the next. A 2D CNN over the whole
spectrogram can't do that without changes, because its kernels look at neighbouring frames
on both sides.

The feature normalisation (log power, then per-bin mean/std from the training set) lives
inside the model as buffers. So the exported ONNX model takes plain magnitudes, and the C++
code doesn't need to know anything about the training statistics.
"""

from typing import Optional, Tuple

import torch
from torch import nn

LOG_EPS = 1e-10


class GRUMaskNet(nn.Module):
    def __init__(self, num_bins: int = 257, hidden: int = 128, layers: int = 2):
        super().__init__()
        self.num_bins = num_bins
        self.hidden = hidden
        self.layers = layers

        self.register_buffer("feat_mean", torch.zeros(num_bins))
        self.register_buffer("feat_std", torch.ones(num_bins))

        self.input_layer = nn.Linear(num_bins, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True)
        self.output_layer = nn.Linear(hidden, num_bins)

    def set_feature_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std.clamp_min(1e-3))

    def features(self, mag: torch.Tensor) -> torch.Tensor:
        # Log compression roughly matches how loudness is perceived, and brings quiet and
        # loud bins into a similar range, which makes training much easier than on raw magnitudes.
        log_power = torch.log(mag * mag + LOG_EPS)
        return (log_power - self.feat_mean) / self.feat_std

    def initial_state(self, batch: int = 1, device=None) -> torch.Tensor:
        return torch.zeros(self.layers, batch, self.hidden, device=device)

    def forward(
        self, mag: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """mag: (batch, frames, bins). Returns mask (batch, frames, bins) and the new GRU state."""
        x = torch.relu(self.input_layer(self.features(mag)))
        y, new_state = self.gru(x, state)
        mask = torch.sigmoid(self.output_layer(y))
        return mask, new_state

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class StreamingWrapper(nn.Module):
    """The interface the C++ code sees: one frame in, one mask out, state passed explicitly.

    ONNX models are stateless, so the GRU state becomes an extra input and output. The C++
    side keeps it in a buffer and feeds state_out of one frame back as state_in of the next.
    """

    def __init__(self, model: GRUMaskNet):
        super().__init__()
        self.model = model

    def forward(self, magnitude: torch.Tensor, state_in: torch.Tensor):
        # magnitude: (1, 1, bins), state_in: (layers, 1, hidden)
        return self.model(magnitude, state_in)


def save_checkpoint(path, model: GRUMaskNet, extra: Optional[dict] = None) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_bins": model.num_bins,
            "hidden": model.hidden,
            "layers": model.layers,
            **(extra or {}),
        },
        path,
    )


def load_checkpoint(path, map_location="cpu") -> Tuple[GRUMaskNet, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = GRUMaskNet(ckpt["num_bins"], ckpt["hidden"], ckpt["layers"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
