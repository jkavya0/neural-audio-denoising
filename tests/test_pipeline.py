"""Tests for the parts that must be exactly right for the C++ inference to work."""

import numpy as np
import pytest
import soundfile as sf
import torch

from denoiser import stft as S
from denoiser.config import DEFAULT
from denoiser.data import PairedSpeechDataset, compute_feature_stats, find_pairs
from denoiser.enhance import enhance, enhance_streaming
from denoiser.loss import compressed_magnitude_loss
from denoiser.metrics import si_sdr
from denoiser.model import GRUMaskNet, StreamingWrapper, load_checkpoint, save_checkpoint


def test_stft_perfect_reconstruction():
    assert S.check_reconstruction(16000) < 1e-10


def test_stft_framing_matches_streaming_processor():
    # Frame k must hold input samples [k*hop - (n_fft - hop), k*hop + hop), zero-padded at the start.
    x = torch.arange(2048, dtype=torch.float64)
    pad = DEFAULT.n_fft - DEFAULT.hop
    xp = torch.nn.functional.pad(x, (pad, 0))
    spec = S.stft(x)
    for k in (0, 1, 5):
        frame = xp[k * DEFAULT.hop : k * DEFAULT.hop + DEFAULT.n_fft]
        expected = torch.fft.rfft(frame * S.sqrt_hann(DEFAULT.n_fft, dtype=torch.float64))
        assert torch.allclose(spec[k], expected)
    assert spec.shape == (2048 // DEFAULT.hop, DEFAULT.num_bins)


def test_model_is_causal():
    torch.manual_seed(0)
    model = GRUMaskNet().eval()
    mag = torch.rand(1, 50, 257)
    changed = mag.clone()
    changed[:, 30:] = torch.rand(1, 20, 257)  # change only the future
    m1, _ = model(mag)
    m2, _ = model(changed)
    assert torch.allclose(m1[:, :30], m2[:, :30])
    assert not torch.allclose(m1[:, 30:], m2[:, 30:])


def test_streaming_equals_offline():
    torch.manual_seed(1)
    model = GRUMaskNet(hidden=32, layers=2).eval()
    x = np.random.default_rng(0).standard_normal(8000).astype(np.float32) * 0.1
    assert np.max(np.abs(enhance(model, x) - enhance_streaming(model, x))) < 1e-5


def test_mask_range_and_feature_stats_are_used():
    model = GRUMaskNet(hidden=16, layers=1).eval()
    mag = torch.rand(2, 10, 257)
    mask, state = model(mag)
    assert mask.shape == mag.shape and state.shape == (1, 2, 16)
    assert float(mask.min()) >= 0.0 and float(mask.max()) <= 1.0
    f0 = model.features(mag)
    model.set_feature_stats(torch.full((257,), 2.0), torch.full((257,), 4.0))
    assert torch.allclose(model.features(mag), (f0 - 2.0) / 4.0, atol=1e-5)


def test_loss_is_zero_for_perfect_mask():
    noisy = torch.rand(1, 5, 257) + 0.5
    clean = noisy * 0.3
    assert float(compressed_magnitude_loss(torch.full_like(noisy, 0.3), noisy, clean)) < 1e-10
    assert float(compressed_magnitude_loss(torch.ones_like(noisy), noisy, clean)) > 1e-3


def test_si_sdr():
    rng = np.random.default_rng(0)
    s = rng.standard_normal(16000)
    assert si_sdr(s, 3.0 * s) > 100  # gain doesn't matter
    assert abs(si_sdr(s, s + 0.1 * rng.standard_normal(16000)) - 20.0) < 0.5


@pytest.fixture
def tiny_dataset(tmp_path):
    rng = np.random.default_rng(0)
    for kind in ("clean", "noisy"):
        (tmp_path / kind).mkdir()
    for i, n in enumerate((20000, 40000, 6000)):
        clean = (0.1 * np.sin(np.arange(n) * 0.05)).astype(np.float32)
        sf.write(tmp_path / "clean" / f"f{i}.wav", clean, 16000)
        sf.write(tmp_path / "noisy" / f"f{i}.wav", clean + 0.05 * rng.standard_normal(n).astype(np.float32), 16000)
    return tmp_path


def test_dataset_segments(tiny_dataset):
    pairs = find_pairs(tiny_dataset)
    ds = PairedSpeechDataset(pairs, segment_seconds=2.0)
    for i in range(len(ds)):
        noisy, clean = ds[i]
        assert noisy.shape == clean.shape == (32000,)
        assert noisy.dtype == torch.float32
    mean, std = compute_feature_stats([p[0] for p in pairs])
    assert mean.shape == std.shape == (257,) and torch.all(std > 0)


def test_checkpoint_roundtrip(tmp_path):
    model = GRUMaskNet(hidden=24, layers=1)
    model.set_feature_stats(torch.randn(257), torch.rand(257) + 0.5)
    save_checkpoint(tmp_path / "m.pt", model)
    loaded, _ = load_checkpoint(tmp_path / "m.pt")
    mag = torch.rand(1, 4, 257)
    assert torch.allclose(model.eval()(mag)[0], loaded(mag)[0])


def test_onnx_export_matches_torch(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from denoiser.enhance import enhance_onnx

    torch.manual_seed(2)
    model = GRUMaskNet(hidden=32, layers=2).eval()
    model.set_feature_stats(torch.full((257,), -5.0), torch.full((257,), 3.0))
    path = tmp_path / "m.onnx"
    torch.onnx.export(
        StreamingWrapper(model), (torch.rand(1, 1, 257), model.initial_state(1)), str(path),
        input_names=["magnitude", "state_in"], output_names=["mask", "state_out"], opset_version=17, dynamo=False,
    )
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(3).standard_normal(6000).astype(np.float32) * 0.1
    assert np.max(np.abs(enhance(model, x) - enhance_onnx(sess, x))) < 1e-4
