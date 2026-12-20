# Technical notes

These are my notes on the theory behind the project and the decisions I made, in the order the
audio goes through the system. The README gives the overview. This document goes into the
details.

## 1. Signal model and what "denoising" means here

The microphone signal is

```
y(n) = s(n) + d(n)
```

where `s` is the clean speech and `d` is additive background noise. The goal is an estimate
of `s` that sounds better and is easier to understand, computed with low delay so it can run
on a live stream.

I don't try to remove reverberation or echo here, only additive noise. That's also what the
VoiceBank+DEMAND dataset contains: clean recordings from 30 speakers mixed with noise from the
DEMAND database (cafés, streets, offices, kitchens and so on), at SNRs of 0 to 15 dB in the
training set and 2.5 to 17.5 dB in the test set.

## 2. Time-frequency representation

### STFT

Speech is only roughly stationary over 20 to 40 ms, so I analyse it in short overlapping frames.
For frame `t` and frequency bin `k`, the STFT is

```
Y(t, k) = S(t, k) + D(t, k)
```

The noise stays additive in the STFT domain because the transform is linear.

Settings, all at 16 kHz:

| Parameter | Value | Reason |
|---|---|---|
| Frame length | 512 samples, 32 ms | Bins are 31.25 Hz apart, enough to separate the harmonics of a voice with a pitch around 100 to 250 Hz |
| Hop | 256 samples, 16 ms | 50 % overlap |
| Window | square-root Hann on analysis and on synthesis | Perfect reconstruction (see below) |
| Bins | 257 | DC to 8 kHz |

### Perfect reconstruction

After processing, each frame is transformed back, windowed again and overlap-added. The two
square-root Hann windows multiply to a normal Hann window. A periodic Hann window shifted by
half its length adds up to exactly 1 everywhere, so if nothing is changed in the spectrum, the
output equals the input. I test this, and the error is around 1e-15.

The window has to be the *periodic* Hann window (divide by N, not N - 1). The symmetric version
doesn't add up to exactly one, which causes a small ripple at the frame rate.

### Framing has to be identical everywhere

This was the most important practical lesson of the project. The model only works on frames
cut exactly like the ones it was trained on. In C++, the streaming STFT collects 256 new
samples and then analyses the latest 512. At the very start, the missing part of the first
frame is zeros. My Python STFT reproduces this by padding 256 zeros at the start of the
signal. With librosa's default (centred frames, reflect padding), the frames would be shifted
and padded differently, and the C++ output would be slightly wrong without any error.

### Latency

A frame can only be processed once all 512 of its samples have arrived, so the output is
delayed by one frame, 32 ms. Computation adds almost nothing (35 µs per frame). Reducing the
latency means shorter frames, which costs frequency resolution.

## 3. Spectral masking

The enhanced spectrum is

```
Ŝ(t, k) = M(t, k) · Y(t, k),   0 ≤ M ≤ 1
```

`M` is the mask. Since `M` is real, only the magnitude changes and the noisy phase is kept.
At SNRs above about 5 dB the phase error is not very audible, so this works well. At very low
SNR it becomes the main limitation.

**Classical version.** The Wiener filter chooses `M = ξ / (1 + ξ)`, where `ξ` is the a-priori
SNR of the bin, i.e. speech power divided by noise power. In practice the noise power has to be
estimated, usually by tracking the spectrum during speech pauses. My Wiener implementation in
realtime-audio-dsp does this with a speech-presence-gated noise tracker and the
decision-directed SNR estimate from Ephraim and Malah. It works well for stationary noise, but
the noise estimate can't follow noise that changes quickly.

**Learned version.** A neural network predicts `M` directly from the noisy spectrum. It has
seen thousands of speech and noise examples, so it learns what speech looks like (harmonic
structure, formants, onsets) and can make a different decision in every frame.

## 4. Version 1: CNN

### Model

```
input:  normalised magnitude spectrogram, 1 × 257 × T
Conv2d 1 -> 16, 3×3, ReLU
Conv2d 16 -> 32, 3×3, ReLU
Conv2d 32 -> 16, 3×3, ReLU
Conv2d 16 -> 1, 3×3, sigmoid
output: mask, 1 × 257 × T
```

- **Target:** the clean/noisy magnitude ratio `|S| / |Y|`, clipped to [0, 1].
- **Loss:** MSE between predicted and target mask.
- **STFT:** librosa, 512-point frames with a hop of 128.

### Results

| | PESQ | STOI |
|---|---|---|
| Noisy | 1.97 | 0.921 |
| CNN | 2.43 | 0.909 |

SNR improved by 6.8 dB on average, and 98 % of the test files got a better PESQ.

### Why I replaced it

1. **Receptive field in both directions.** Each 3×3 convolution uses one frame before and one
   frame after the current one. Four layers stacked give a receptive field of 9 frames, 4 of
   them in the future. So the output for frame t can't be computed before frame t + 4 has
   arrived. In my implementation the CNN also processed the whole spectrogram at once, so
   it needed the complete file. It couldn't run on a live stream.
2. **Small context.** 4 frames at a hop of 128 samples cover only 32 ms on each side. That's too short
   to learn what the background noise sounds like over time, which is exactly what a noise
   estimator does.
3. **Mask loss.** MSE on the mask treats every bin equally, including bins with almost no
   energy, where any mask value would make no audible difference. The loss is dominated by
   bins that don't matter.
4. **No better than DSP.** My Wiener filter reached the same PESQ (2.43) on the same test set,
   and both lowered STOI a little. The CNN removed noise but also damaged some of the speech.

## 5. Version 2: causal GRU

### How a GRU works

A recurrent layer keeps a hidden state vector `h` and updates it once per time step from the
new input `x`. A GRU does the update with two gates, each a sigmoid layer with values between
0 and 1:

- **Reset gate `r`:** how much of the old state to use when computing the new candidate state.
  When it's close to 0, the layer can start fresh, for example at a speech onset.
- **Update gate `z`:** how much of the state to replace. When it's close to 0, the old state is
  kept almost unchanged, so information can be carried over many frames. That's how the model
  remembers the background noise.

```
r = σ(W_r x + U_r h_prev)
z = σ(W_z x + U_z h_prev)
h_candidate = tanh(W x + U (r ⊙ h_prev))
h = (1 - z) ⊙ h_prev + z ⊙ h_candidate
```

The gates solve the vanishing-gradient problem of a plain RNN: when `z` is small, the
gradient flows back through `h_prev` almost unchanged, so the network can learn dependencies
over many frames.

Compared with an LSTM, a GRU has one gate less and no separate cell state. For the same hidden
size it has about 25 % fewer parameters and runs faster. Published comparisons for speech
enhancement show small differences in quality, so for a real-time model the GRU is the better
trade-off.

### Model

```
|Y(t, :)|                 257 magnitudes of the current frame
log(|Y|² + 1e-10)         log power
(x - mean_k) / std_k      per-bin normalisation, statistics from the training set
Linear 257 -> 128, ReLU   compresses the spectrum into a feature vector
GRU, 2 layers, 128 units  temporal context, state carried between frames
Linear 128 -> 257         one value per bin
sigmoid                   mask between 0 and 1
```

- 264,321 parameters, about 0.26 million multiply-accumulates per frame.
- The normalisation statistics are stored inside the model as fixed buffers. The exported
  ONNX model therefore takes plain magnitudes, and the C++ code doesn't need to know them.

### Why it fits the problem better

| | CNN (v1) | GRU (v2) |
|---|---|---|
| Uses future frames | yes, 4 | no |
| Context | ±32 ms | the whole past, through the state |
| Runs on a stream | no | yes |
| Cost per frame | depends on the input size | constant |
| PESQ / STOI | 2.43 / 0.909 | 2.68 / 0.935 |

### Loss

```
L = mean( (|M·Y|^0.3 - |S|^0.3)² )
```

- **Comparing magnitudes instead of masks:** the error in each bin is scaled by how much
  energy the bin has, so silent bins don't dominate the loss.
- **Power-law compression with 0.3:** speech energy is concentrated below 1 kHz. Without
  compression, the loss would mostly measure the loud low-frequency bins, and quiet
  high-frequency consonants (s, f, t, k) would be ignored. Those carry a lot of
  intelligibility, which is likely why STOI improved with the GRU but not with the CNN.

### Training

- 10,994 training and 578 validation recordings (5 % split, fixed seed).
- One random 2-second segment per recording per epoch (125 frames). Random crops act as
  simple data augmentation.
- Adam, learning rate 1e-3, halved after 3 epochs without improvement (this happened once,
  after epoch 18), gradient-norm clipping at 5. Recurrent networks sometimes produce large
  gradients, and clipping prevents single bad batches from destroying the training.
- 30 epochs, about one minute each on a laptop CPU. I kept the checkpoint with the lowest
  validation loss (epoch 28), not the last one.

The validation loss was still decreasing slowly at the end, so a longer run would probably
gain a little more.

## 6. Evaluation

### Metrics

- **PESQ (wideband, ITU-T P.862.2)** compares the enhanced signal with the clean reference
  through a model of human hearing and predicts a mean opinion score between 1 and 4.5. It's
  the standard quality metric for this dataset.
- **STOI** measures how well the temporal envelopes of short frequency bands match the clean
  speech, from 0 to 1. It correlates well with intelligibility.
- **SI-SDR** is the ratio between the part of the output that matches the clean signal and
  everything else, in dB. It doesn't depend on the overall gain.

### Results on all 824 test recordings

| Method | Real time | PESQ | STOI | SI-SDR (dB) |
|---|---|---|---|---|
| Noisy input | - | 1.97 | 0.921 | 8.4 |
| Wiener filter | yes | 2.43 | 0.910 | 15.5 |
| CNN (v1) | no | 2.43 | 0.909 | - |
| GRU (v2) | yes | 2.68 | 0.935 | 17.1 |

How I read these numbers:

- **The Wiener filter is a strong baseline.** Published Wiener results on this test set are
  around 2.2 PESQ. Mine reaches 2.43 because of the decision-directed SNR estimate and the gain
  floor. Including it showed that the CNN wasn't adding much.
- **The GRU improves on all three metrics.** The PESQ gain over the Wiener filter is 0.25, and
  the SI-SDR gain is 1.6 dB.
- **STOI is the most interesting difference.** Both the Wiener filter and the CNN reduce it,
  the GRU increases it. My explanation is the combination of temporal context (it can tell
  noise from speech onsets better) and the compressed loss, which keeps the weak
  high-frequency consonants.
- **For context:** large state-of-the-art models reach PESQ above 3.3 on this test set. They
  use future frames, complex spectra and millions of parameters. For a causal model with 264k
  parameters running at 0.5 % CPU, 2.68 is a reasonable result.

## 7. From PyTorch to C++

### Exporting a recurrent model to ONNX

ONNX models are stateless: every call is independent. To run a GRU one frame at a time, I
export it with the hidden state as an additional input and output:

```
inputs:  magnitude (1, 1, 257), state_in  (2, 1, 128)
outputs: mask      (1, 1, 257), state_out (2, 1, 128)
```

The caller keeps the state and feeds `state_out` of one frame into `state_in` of the next.
Mathematically this is the same as running the GRU over the whole sequence. The export script
checks it: ONNX Runtime frame by frame against PyTorch on the full sequence, with a maximum
difference of 1.2e-7.

### C++ inference

For each frame:

1. Write the 257 magnitudes into the input buffer.
2. Run the ONNX model once. It reads magnitude and state, and writes mask and new state.
3. Multiply each complex bin by its mask value.
4. Copy the new state into the input state buffer for the next frame.

Real-time considerations:

- **No allocation per frame.** The four ONNX Runtime tensors are created once in the
  constructor and point at preallocated `std::vector` buffers. Memory allocation in an audio
  callback can take unpredictable time, which causes dropouts.
- **One thread.** For a model this small, distributing the work over several threads costs
  more than it saves, and an audio thread shouldn't wait for other threads.
- **Independent of block size.** Audio drivers deliver blocks of different sizes. The STFT
  buffers samples internally until a full hop has arrived, so the output is identical for any
  block size. The parity test checks block sizes 1, 64, 128, 333 and 1024.

### Verification

The export script saves a reference input and the expected output. The C++ test processes the
same input and compares sample by sample. The maximum difference is 3.5e-7, the level of
float32 rounding. That confirms that framing, windowing, normalisation, state handling and
mask application are all the same in both implementations.

### Performance

On my laptop, one model call takes 35 µs and a new frame arrives every 16 ms. That's a CPU
load of about 0.5 % of one core with 128-sample blocks, and no missed deadlines.

## 8. Design questions

**Why mask the spectrum instead of predicting the clean spectrum directly?**
A mask has a fixed range (0 to 1), is easy to learn and can't create sounds that weren't in the
input. Predicting the clean spectrum directly is more flexible, but needs a larger model and
can generate artefacts.

**Why log-power features?**
Speech magnitudes cover more than 60 dB. On a linear scale, the network would mostly see the
loud bins. The log scale compresses this range, similar to how loudness is perceived.

**What happens at the start of a stream?**
The GRU state starts at zero, so the model has no context for the first frames. It adapts
within a few hundred milliseconds, which is also roughly how long a classical noise estimator
needs.

**How would this run on an embedded device?**
0.26 million multiply-accumulates per frame at 62.5 frames per second is about 17 million per
second, which fits a Cortex-M7 or a small DSP core. The next steps would be int8 quantisation,
measuring the quality loss with the same metrics, and a fixed-point GRU implementation or a
framework like TFLite Micro or CMSIS-NN.

**How would you reduce the latency below 32 ms?**
Shorter frames reduce latency but give coarser frequency resolution. Another option, used in
hearing aids, is a long analysis window with a short synthesis window, so the frequency
resolution stays good while the delay drops.

**What limits the quality most?**
Keeping the noisy phase, the mask being limited to 1 (it can't restore speech that the noise
covered), and the model size. A complex mask and a slightly larger model would be the first
things I'd try.
