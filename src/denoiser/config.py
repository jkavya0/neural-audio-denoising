"""Signal-processing settings shared by training, export and the C++ inference.

These values have to be the same everywhere. The model learns on frames with a specific
size, hop and window; if the C++ code frames the audio differently, the model sees
inputs it was never trained on.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class FrameConfig:
    sample_rate: int = 16000
    n_fft: int = 512  # 32 ms frames
    hop: int = 256  # 50 % overlap, as used by rtdsp::StftProcessor

    @property
    def num_bins(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def latency_samples(self) -> int:
        # The streaming STFT can only output a frame once it has seen all of it,
        # so input to output delay is one frame.
        return self.n_fft


DEFAULT = FrameConfig()
