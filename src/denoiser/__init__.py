"""Real-time speech denoising with a causal GRU spectral mask estimator."""

from denoiser.config import FrameConfig
from denoiser.model import GRUMaskNet

__all__ = ["FrameConfig", "GRUMaskNet"]
