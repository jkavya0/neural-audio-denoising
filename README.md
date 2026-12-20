# Real-Time Neural Speech Denoising (PyTorch → ONNX → C++)

[![CI](https://github.com/jkavya0/neural-audio-denoising/actions/workflows/ci.yml/badge.svg)](https://github.com/jkavya0/neural-audio-denoising/actions/workflows/ci.yml)

A causal GRU network that suppresses background noise in speech, trained in PyTorch on
VoiceBank+DEMAND, exported to ONNX and run **frame by frame in C++** with ONNX Runtime.
The C++ side reuses the streaming STFT engine from
[realtime-audio-dsp](https://github.com/jkavya0/realtime-audio-dsp), and a parity test
checks that it produces the same output as Python, sample by sample.

```
noisy audio ──► STFT (512 / 256, √Hann) ──► |X| ──► GRU mask net ──► mask × X ──► inverse STFT ──► enhanced audio
                    ▲                                    ▲   │
                    │                                    └───┘ hidden state carried to the next frame
          rtdsp::StftProcessor (C++)                 ONNX Runtime (C++)
```

## Results

Evaluated on the full VoiceBank+DEMAND test set (824 recordings, speakers and noise types not
seen in training).

| Method | Runs in real time | PESQ (WB) | STOI | SI-SDR (dB) |
|---|---|---|---|---|
| Noisy input | – | 1.97 | 0.921 | 8.4 |
| Wiener filter ([realtime-audio-dsp](https://github.com/jkavya0/realtime-audio-dsp)) | yes | 2.43 | 0.910 | 15.5 |
| CNN mask, version 1 ([`v1-cnn`](https://github.com/jkavya0/neural-audio-denoising/tree/v1-cnn)) | no | 2.43 | 0.909 | – |
| **Causal GRU mask (this version)** | **yes** | **2.68** | **0.935** | **17.1** |

- The GRU improves quality (PESQ +0.71 over the noisy input) and is the only method here that
  also improves **intelligibility** (STOI). The Wiener filter and the CNN both reduce it slightly.
- The first version of this project used a 2D CNN over the whole spectrogram. It needs all
  frames of a recording at once, so it can't run in real time, and it only matched the
  classical Wiener filter. Redesigning it as a causal GRU fixed both. See
  [Version 1](#version-1-cnn) below.
- Full numbers: [docs/results/metrics.md](docs/results/metrics.md),
  training log: [docs/results/history.csv](docs/results/history.csv).

![Spectrograms: noisy, enhanced, clean](docs/images/spectrogram_example.png)

Audio examples (noisy / enhanced / clean):
[p232_003 noisy](docs/audio/p232_003_noisy.wav) · [enhanced](docs/audio/p232_003_enhanced.wav) · [clean](docs/audio/p232_003_clean.wav),
[p232_002 noisy](docs/audio/p232_002_noisy.wav) · [enhanced](docs/audio/p232_002_enhanced.wav) · [clean](docs/audio/p232_002_clean.wav)

**Training:** 30 epochs on CPU, about one minute per epoch. Best validation loss at epoch 28.

![Training curve](docs/images/training_curve.png)

**Real-time performance** (C++, `nad_enhance`, laptop CPU, one thread):

| | |
|---|---|
| Model size | 264k parameters, 1 MB ONNX file ([models/denoiser.onnx](models/denoiser.onnx)) |
| Algorithmic latency | 32 ms (one 512-sample frame at 16 kHz) |
| Model call per frame | 35 µs, while a new frame arrives every 16 ms |
| CPU load | 0.5 % of one core with 128-sample blocks, no deadline misses |
| C++ vs. Python output | max difference 3.5e-7, identical for block sizes 1 to 1024 |

## How it works

A detailed explanation of every step is in **[docs/WALKTHROUGH.md](docs/WALKTHROUGH.md)**. In short:

1. **STFT**: 512-sample frames (32 ms), 256 hop, square-root Hann window. The Python STFT
   cuts frames exactly like the C++ streaming processor does, so the model sees the same input
   in training and in deployment.
2. **Features**: log power per bin, normalised with per-bin training statistics. The statistics
   are stored inside the model, so the ONNX file takes plain magnitudes.
3. **Model**: Linear → 2-layer GRU (128 units) → Linear → sigmoid, giving one gain per
   frequency bin. The GRU only looks at past frames (causal), so it can run in real time.
4. **Training**: loss on power-law compressed magnitudes of the enhanced vs. clean spectrum,
   Adam, 2 s random segments, best checkpoint by validation loss.
5. **ONNX export**: the GRU hidden state becomes an explicit input/output
   (`magnitude, state_in → mask, state_out`), so a stateless ONNX model can run as a
   recurrent network one frame at a time.
6. **C++ inference**: `NeuralDenoiser` derives from `rtdsp::StftProcessor` and runs the
   model once per frame. Tensors are bound to preallocated buffers (no allocation per frame),
   and the state is fed back each frame.

## Project structure

```
src/denoiser/          Python package
  config.py              STFT settings shared by everything
  stft.py                STFT / inverse STFT matching the C++ framing
  model.py               GRUMaskNet and the streaming wrapper for export
  data.py                paired dataset, feature statistics
  loss.py                compressed magnitude loss
  enhance.py             offline, streaming and ONNX Runtime inference
  metrics.py             PESQ, STOI, SI-SDR
scripts/
  extract_dataset.py     VoiceBank+DEMAND parquet → WAV pairs
  train.py               training
  evaluate.py            test-set metrics, optional baseline comparison
  export_onnx.py         ONNX export + PyTorch/ONNX check + C++ reference files
  enhance_file.py        denoise one WAV in Python
  run_wiener_baseline.sh classical baseline over the test set
  plot_results.py        training curve and spectrogram figures
  make_synthetic_dataset.py  tiny synthetic data for tests / CI
cpp/
  include/neural_denoiser.hpp, src/neural_denoiser.cpp   streaming inference
  apps/nad_enhance.cpp   command-line tool with timing
  tests/test_parity.cpp  C++ vs. Python comparison
tests/                 pytest suite
docs/WALKTHROUGH.md    explanation of every step
docs/results, docs/audio, docs/images   metrics, examples, figures
models/denoiser.onnx   trained model, plus reference files for the C++ test
```

## Reproducing

### 1. Python setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -e ".[dev,data]"
pytest -q
```

### 2. Data

```bash
pip install huggingface_hub
hf download JacobLinCool/VoiceBank-DEMAND-16k --repo-type dataset --local-dir data/parquet
python scripts/extract_dataset.py --parquet data/parquet/data --out data/voicebank
```

### 3. Train, evaluate, export

```bash
python scripts/train.py --data data/voicebank/train --out runs/gru --epochs 30
python scripts/evaluate.py --ckpt runs/gru/best.pt --data data/voicebank/test --out results
python scripts/export_onnx.py --ckpt runs/gru/best.pt --out models/denoiser.onnx
```

To include the classical baseline, build realtime-audio-dsp, then:

```bash
scripts/run_wiener_baseline.sh /path/to/rtdsp_denoise data/voicebank/test/noisy results/wiener
python scripts/evaluate.py --ckpt runs/gru/best.pt --data data/voicebank/test --out results --baseline results/wiener
```

### 4. C++

Download an ONNX Runtime release package (e.g. `onnxruntime-linux-x64-1.20.1.tgz` from
[GitHub releases](https://github.com/microsoft/onnxruntime/releases)) and extract it.

```bash
cmake -S cpp -B cpp/build -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-1.20.1
cmake --build cpp/build --parallel
ctest --test-dir cpp/build --output-on-failure          # C++ output vs. Python reference
./cpp/build/nad_enhance models/denoiser.onnx noisy.wav enhanced.wav --block 128
```

## Tests

- **Python (pytest):** STFT perfect reconstruction and framing identical to the C++ processor,
  causality of the model, frame-by-frame inference equal to full-sequence inference, feature
  statistics, loss, SI-SDR, checkpoint save/load, ONNX Runtime vs. PyTorch.
- **C++ (CTest):** streaming output matches the Python reference at block sizes 1, 64, 128,
  333 and 1024.
- **CI:** runs the tests, trains a tiny model on synthetic data, exports it, builds the C++
  inference against ONNX Runtime and runs the parity check and a benchmark.

## Version 1 (CNN)

The first version (branch [`v1-cnn`](https://github.com/jkavya0/neural-audio-denoising/tree/v1-cnn))
used a 4-layer 2D CNN on normalised magnitude spectrograms, trained with an MSE loss against a
clipped clean/noisy magnitude-ratio mask. On the same test set it reached PESQ 2.43 and an SNR improvement of 6.8 dB,
but STOI dropped slightly (0.921 → 0.909).

Two problems led to this redesign:
- **Not causal.** Every 3×3 convolution looks at the previous *and the next* frame, so the
  network needs future audio. It could only run on complete files, not on a live stream.
- **Framing mismatch.** Training used librosa's centred STFT (hop 128), while a streaming
  C++ implementation naturally frames the signal differently. Version 2 defines the framing
  once and uses it in Python and C++.

## Limitations and next steps

- **Magnitude-only masking** keeps the noisy phase and can't amplify, which limits quality at
  low SNR. Complex-valued masks or phase-aware models would go further.
- **32 ms latency** comes from the frame length. Shorter frames or asymmetric windows would
  reduce it at some cost in frequency resolution.
- **int8 quantisation** and measuring on an embedded target (e.g. Cortex-M7 with TFLite Micro
  or CMSIS-NN) would be the step towards hearing aids or headsets.
- Training data is VoiceBank+DEMAND only; more noise types and reverberation would improve
  robustness on real recordings.

## References

- C. Valentini-Botinhao et al., "Investigating RNN-based speech enhancement methods for
  noise-robust Text-to-Speech", SSW 2016 (VoiceBank+DEMAND)
- J.-M. Valin, "A Hybrid DSP/Deep Learning Approach to Real-Time Full-Band Speech
  Enhancement" (RNNoise), MMSP 2018
- K. Cho et al., "Learning Phrase Representations using RNN Encoder-Decoder" (GRU), 2014
- ITU-T P.862.2 (wideband PESQ); C. Taal et al., STOI, 2011
