"""Offline and streaming inference in Python.

enhance() runs the whole recording through the GRU at once. enhance_streaming() feeds it
one frame at a time and carries the state forward, which is what the C++ code does. Both
give the same result (checked in the tests); the offline version is just faster in Python.
"""

import numpy as np
import torch

from denoiser import stft as S
from denoiser.config import DEFAULT, FrameConfig
from denoiser.model import GRUMaskNet


@torch.no_grad()
def enhance(model: GRUMaskNet, noisy: np.ndarray, cfg: FrameConfig = DEFAULT) -> np.ndarray:
    x = torch.as_tensor(noisy, dtype=torch.float32)
    spec = S.stft(x, cfg)  # (frames, bins)
    mask, _ = model(S.magnitude(spec).unsqueeze(0))
    out = S.istft(spec * mask[0], len(x), cfg)
    return out.numpy()


@torch.no_grad()
def enhance_streaming(model: GRUMaskNet, noisy: np.ndarray, cfg: FrameConfig = DEFAULT) -> np.ndarray:
    x = torch.as_tensor(noisy, dtype=torch.float32)
    spec = S.stft(x, cfg)
    state = model.initial_state(1)
    masks = []
    for t in range(spec.shape[0]):
        frame = S.magnitude(spec[t]).view(1, 1, -1)
        m, state = model(frame, state)
        masks.append(m[0, 0])
    mask = torch.stack(masks) if masks else torch.zeros_like(spec.real)
    return S.istft(spec * mask, len(x), cfg).numpy()


def enhance_onnx(session, noisy: np.ndarray, cfg: FrameConfig = DEFAULT) -> np.ndarray:
    """Frame-by-frame inference with ONNX Runtime, mirroring the C++ loop."""
    x = torch.as_tensor(noisy, dtype=torch.float32)
    spec = S.stft(x, cfg)
    mags = S.magnitude(spec).numpy()
    state_shape = [d for d in session.get_inputs()[1].shape]
    state = np.zeros(state_shape, dtype=np.float32)
    masks = np.zeros_like(mags)
    for t in range(mags.shape[0]):
        m, state = session.run(None, {"magnitude": mags[t].reshape(1, 1, -1), "state_in": state})
        masks[t] = m[0, 0]
    return S.istft(spec * torch.from_numpy(masks), len(x), cfg).numpy()
