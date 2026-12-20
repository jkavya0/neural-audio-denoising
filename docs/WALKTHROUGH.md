# Walkthrough: from noisy audio to C++ real-time inference

This document explains how the project fits together, in the order the data flows through it.
Read it next to the code. Each section names the file it's about.

---

## 1. The problem

A microphone signal is `noisy = speech + noise`. We want an estimate of `speech` that:

- sounds better (measured with PESQ) and is easier to understand (STOI),
- works **while the audio is coming in**, with low latency, like in a call or a hearing aid,
- runs on a CPU in a fraction of real time.

The approach is **spectral masking**: transform to the frequency domain, scale each
frequency bin by a gain between 0 and 1, transform back. Noise-dominated bins get a low
gain, speech-dominated bins a gain near 1. Classical methods (like the Wiener filter in
`realtime-audio-dsp`) compute this gain from a noise estimate. Here a neural network learns
to predict it from data.

---

## 2. Framing the signal: STFT (`src/denoiser/stft.py`)

Speech changes over time, so we analyse it in short frames:

| Setting | Value | Why |
|---|---|---|
| Sample rate | 16 kHz | VoiceBank+DEMAND is 16 kHz; covers the speech band |
| Frame size (n_fft) | 512 samples = 32 ms | Long enough to resolve harmonics (31 Hz bins), short enough that speech is roughly stationary |
| Hop | 256 samples = 16 ms | 50 % overlap |
| Window | square-root Hann, on analysis and synthesis | The two windows multiply to a Hann window, and Hann windows at 50 % overlap sum to 1, so analysis + synthesis reconstructs the input exactly |

Each frame becomes **257 complex bins** (DC to 8 kHz). The model only looks at their
magnitudes. The enhanced signal uses `mask × noisy spectrum`, which keeps the noisy phase.

**The most important detail in the whole project:** Python and C++ must cut the signal into
*exactly* the same frames. The C++ code uses `rtdsp::StftProcessor` from realtime-audio-dsp.
It waits for 256 new samples, then analyses the latest 512. At the very start, the part of
the frame before the first sample is zeros. `stft.py` reproduces this by padding 256 zeros
at the front. `test_stft_framing_matches_streaming_processor` checks it, and the C++ parity
test checks the end result.

If the framing were different (say, librosa's default centred frames), the model would get
inputs in C++ that it never saw in training. The output would be slightly or badly wrong,
with no error message.

**Latency:** a frame can only be processed once all 512 samples have arrived, so the output
is delayed by 512 samples = **32 ms**. Most of this is the frame length, not computation.

---

## 3. Features (`GRUMaskNet.features` in `src/denoiser/model.py`)

The network input per frame is:

1. **log power**: `log(|X|² + ε)`. Speech magnitudes span a huge range (quiet consonants vs.
   loud vowels, low vs. high frequencies). The log compresses this and roughly matches how
   we hear loudness.
2. **per-bin normalisation**: subtract the mean and divide by the standard deviation of that
   bin over the training set (`compute_feature_stats` in `data.py`). Neural networks train
   much better when inputs are around zero with similar scales.

The mean and std are stored **inside the model** as buffers. So the ONNX model takes raw
magnitudes, and the C++ code doesn't need to load or apply any statistics. That's one less
thing that could get out of sync.

---

## 4. The model (`src/denoiser/model.py`)

```
magnitude (257) → features → Linear 257→128 → ReLU → GRU (2 layers, 128) → Linear 128→257 → sigmoid → mask (257)
```

About 264k parameters, about 1 MB as float32.

**Why a GRU?** A GRU (gated recurrent unit) processes a sequence step by step and keeps a
hidden state, a summary of everything it has seen so far. Its gates learn what to keep
and what to forget. For denoising this is useful: the noise characteristics are learned over
many frames ("the background has been this fan noise for the last second"), while the speech
decision is made per frame.

**Causal:** the GRU only uses past and current frames. That's required for real time:
we can't wait for future audio. `test_model_is_causal` changes only future frames and checks
that past outputs stay the same. The earlier 2D CNN version looked at neighbouring frames on
both sides, so it couldn't run frame by frame.

**Why sigmoid?** It squeezes the output into (0, 1), which is exactly the range of a gain.

**Why a mask instead of predicting the clean spectrum directly?** A mask is a bounded,
easy-to-learn target. The network only has to decide how much of each bin to keep, not
generate the speech itself.

---

## 5. Training (`scripts/train.py`, `src/denoiser/loss.py`)

**Data:** VoiceBank+DEMAND has 11,572 training pairs (28 speakers, noise types from the
DEMAND database at 0–15 dB SNR) and 824 test pairs from different speakers and noise types.
5 % of the training set is held out for validation.

**Segments:** each epoch takes a random 2 s piece of every recording (125 frames). Random
crops are a cheap form of augmentation. Fixed-length segments let us batch them.

**Loss:** `mean((|M·Y|^0.3 − |S|^0.3)²)`, where M is the mask, Y the noisy and S the clean
spectrum.
- It compares *enhanced magnitudes*, not masks. A mask error in an empty bin is harmless,
  in a loud speech bin it's not. This weighting happens automatically.
- The **0.3 power compression** stops loud low-frequency bins from dominating, so quiet
  high-frequency speech (s, f, t sounds) also gets attention.

**Optimiser:** Adam, learning rate 1e-3, halved when validation loss stops improving for 3
epochs. Gradients are clipped at norm 5, because recurrent networks occasionally produce
large gradients that can destabilise training.

**Checkpoint:** the model with the lowest *validation* loss is kept (`best.pt`), not the last
one, to avoid using an over-fitted model.

---

## 6. Evaluation (`scripts/evaluate.py`, `src/denoiser/metrics.py`)

| Metric | What it measures | Range |
|---|---|---|
| PESQ (wideband) | predicted perceived quality, standardised by ITU-T | 1 – 4.5 |
| STOI | predicted intelligibility | 0 – 1 |
| SI-SDR | signal-to-distortion ratio, ignoring overall gain | dB |

The table compares three things: the noisy input (the starting point), the classical Wiener
filter from realtime-audio-dsp (`scripts/run_wiener_baseline.sh`), and this model. The
comparison with a DSP baseline shows what the neural network actually adds.

Results on the 824 test recordings:

| Method | PESQ | STOI | SI-SDR |
|---|---|---|---|
| Noisy input | 1.97 | 0.921 | 8.4 dB |
| Wiener filter (realtime-audio-dsp) | 2.43 | 0.910 | 15.5 dB |
| CNN, version 1 (offline) | 2.43 | 0.909 | – |
| GRU (this version) | 2.68 | 0.935 | 17.1 dB |

For context: large state-of-the-art models reach PESQ above 3.3 on this test set, but they are
non-causal or far bigger. For a small causal model that runs at 0.5 % CPU, 2.68 is a good result.
The Wiener filter scoring as well as the CNN in PESQ shows that a well-tuned DSP baseline is
hard to beat. That's exactly why it belongs in the comparison.

---

## 7. ONNX export (`scripts/export_onnx.py`)

ONNX is a standard file format for trained models. ONNX Runtime is Microsoft's inference
engine that runs it from C++, Python, C#, on phones etc., without PyTorch.

ONNX models are **stateless**: every call is independent. But our GRU needs its state from
the previous frame. The solution (`StreamingWrapper`) is to make the state an explicit
input and output:

```
inputs:  magnitude (1, 1, 257)    state_in  (2, 1, 128)
outputs: mask      (1, 1, 257)    state_out (2, 1, 128)
```

The caller keeps the state and passes `state_out` of frame t as `state_in` of frame t+1.
Mathematically this is identical to running the GRU over the whole sequence at once.
`test_streaming_equals_offline` checks this in PyTorch, and the export script checks ONNX
Runtime (frame by frame) against PyTorch (full sequence). Typical difference: 1e-8.

The export also writes `reference/input.wav` and `reference/expected.wav` for the C++ test.

---

## 8. C++ inference (`cpp/`)

`NeuralDenoiser` derives from `rtdsp::StftProcessor`, so all the framing, windowing, FFT and
overlap-add come from the realtime-audio-dsp project (fetched by CMake). It only overrides
`processSpectrum()`, which is called once per frame:

```cpp
for k: mag_[k] = |bins[k]|                  // 1. magnitudes into the input buffer
session_->Run(...)                          // 2. model: mag_ + stateIn_ → mask_ + stateOut_
for k: bins[k] *= mask_[k]                  // 3. apply the gain, keep the phase
copy(stateOut_ → stateIn_)                  // 4. state for the next frame
```

Real-time details:
- **No allocation per frame.** The four `Ort::Value` tensors are created once in the
  constructor and point directly at member `std::vector`s. ONNX Runtime reads inputs from
  and writes outputs into those buffers.
- **One thread.** For a model this small, starting a thread pool costs more than it saves,
  and an audio thread shouldn't depend on other threads being scheduled.
- **Shapes from the model.** The tensor sizes are read from the ONNX file, so a model with a
  different hidden size works without code changes.
- **Block size doesn't matter.** The audio driver may deliver 64, 128 or 333 samples per
  callback; `StftProcessor` collects them into hops internally. The parity test runs with
  block sizes 1, 64, 128, 333 and 1024 and expects identical output.

**Parity test** (`cpp/tests/test_parity.cpp`): runs the C++ pipeline on `reference/input.wav`
and compares with `reference/expected.wav` from Python. A difference below 1e-4 means
framing, windowing, state handling and mask application are all identical.

**Performance:** one model call takes about 35 µs on a laptop CPU (measured with
`nad_enhance`), while a new frame arrives every 16 ms, so the CPU load is about 0.5 % of one core.

---

## 9. Questions you'll likely be asked

**Why not just use the Wiener filter?** It needs a noise estimate, which assumes the noise
changes slowly. Non-stationary noise (babble, clatter, traffic) breaks that assumption. A
learned model has seen many noise types and can react within a frame. In the results, the
GRU gains 0.25 PESQ over the Wiener filter and is the only method that improves STOI.

**Why did you replace the CNN?** It wasn't causal: each 3×3 convolution looks one frame into
the future, and stacking four of them needs several future frames, so it could only process
complete files. It also only matched the Wiener filter. The GRU is causal by design, runs frame
by frame with a state, and scored better on every metric.

**What limits quality here?** Magnitude-only masking keeps the noisy phase, which caps quality
at low SNR. The mask can't exceed 1, so it can't restore suppressed speech. The model is small
and causal. Improvements: complex masks or phase-aware models (e.g. DCCRN), more context
(larger GRU, more layers), better losses (multi-resolution STFT, SI-SDR), data augmentation
with more noise types and reverberation.

**How would you reduce latency below 32 ms?** Shorter frames (e.g. 256 = 16 ms) cost frequency
resolution. Alternatively use asymmetric analysis/synthesis windows (long analysis, short
synthesis), as used in hearing aids, or a time-domain model.

**How would you run this on an embedded device?** Quantise to int8 (ONNX Runtime and TFLite
support this), check the accuracy loss with the same metrics, and measure on the target. A
model this size needs about 0.26 million multiply-accumulates per frame, i.e. about 17 million
per second at 62.5 frames/s, which fits a Cortex-M7 or a DSP core. Frameworks: TFLite Micro, CMSIS-NN, or a hand-written GRU in fixed point.

**How do you know the C++ version is correct?** The parity test compares sample by sample
with the Python reference, at several block sizes. Plus the Python tests that check STFT
framing, causality and streaming equivalence.

**What happens at the start of a stream?** The GRU state starts at zero, so the first few
frames are processed without context. In practice the model adapts within ~100–200 ms.
