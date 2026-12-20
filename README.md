# Real-Time Neural Speech Denoising

[![CI](https://github.com/jkavya0/neural-audio-denoising/actions/workflows/ci.yml/badge.svg)](https://github.com/jkavya0/neural-audio-denoising/actions/workflows/ci.yml)

This project removes background noise from speech using a small recurrent neural network.
I trained the model in PyTorch on the VoiceBank+DEMAND dataset, exported it to ONNX and
wrote a C++ program that runs it frame by frame on a live audio stream, the way it would run
in a headset, a hearing aid or a video call.

The project went through two versions. The first used a CNN and worked well offline, but it
could not run in real time. The second version replaces it with a causal GRU, which is both
better and streamable. Both are described below, because the comparison was the most useful
part of the work for me.

## The idea: spectral masking

Noisy speech is `clean speech + noise`. In the time domain the two are mixed together, but in
the frequency domain they often occupy different regions: speech has harmonics and formants
that change every few tens of milliseconds, while background noise such as fans, traffic or
babble is spread out differently.

So the signal is processed in the short-time Fourier transform (STFT) domain:

1. Cut the audio into overlapping frames of 32 ms and compute the spectrum of each frame.
2. For every frequency bin of every frame, estimate a gain between 0 and 1. A bin that is
   mostly speech gets a gain close to 1, a bin that is mostly noise gets a small gain.
3. Multiply the noisy spectrum by these gains (the "mask") and transform back to audio.

Only the magnitude is changed. The noisy phase is kept, which works well at moderate SNR and
keeps the model simple.

A classical Wiener filter does the same thing, but computes the gain from an estimate of the
noise spectrum. That estimate assumes the noise changes slowly, which fails for noises like
babble or clatter. The neural network instead learns from thousands of examples what speech
looks like in a spectrum, so it can decide per bin and per frame.

## Version 1: CNN (offline)

The first model was a four-layer 2D convolutional network that looked at the whole
spectrogram as an image. Input was the normalised magnitude spectrogram, and the target was
the ratio between clean and noisy magnitude, clipped to [0, 1]. I trained it with an MSE loss
on the mask.

On the test set it improved PESQ from 1.97 to 2.43 and SNR by 6.8 dB on average, which looked
good at first. Two things made me redesign it:

- **It was not causal.** A 3×3 convolution looks at the previous frame, the current frame and
  the next frame. With four stacked layers, every output depends on several frames from the
  future. The model therefore needed the whole recording before it could produce anything,
  so it could only process finished files, not a stream.
- **It did not beat classical DSP.** When I ran my own Wiener filter (from my
  [realtime-audio-dsp](https://github.com/jkavya0/realtime-audio-dsp) project) on the same test
  set, it reached the same PESQ of 2.43. Both methods also lowered intelligibility (STOI)
  slightly. So the CNN had not learned much that a well-tuned DSP algorithm can't do.

There was also a practical problem. The CNN was trained on frames from librosa's centred STFT
with a hop of 128 samples, while my C++ code framed the audio differently. Any difference in
framing means the model sees different inputs in C++ than in training, and the output becomes
wrong without any error message.

The CNN version is kept in the branch
[`v1-cnn`](https://github.com/jkavya0/neural-audio-denoising/tree/v1-cnn).

## Version 2: causal GRU (real time)

The second model processes one frame at a time:

```
magnitude of one frame (257 bins)
  -> log power, normalised per frequency bin
  -> linear layer, 257 -> 128, ReLU
  -> GRU, 2 layers, 128 units          (keeps a hidden state between frames)
  -> linear layer, 128 -> 257, sigmoid
  -> mask (257 gains between 0 and 1)
```

It has 264k parameters, about 1 MB.

### Why a GRU

A GRU (gated recurrent unit) is a recurrent layer: it reads a sequence one step at a time and
carries a hidden state that summarises everything it has seen so far. Two gates decide how
much of the old state to keep and how much new information to take in. For denoising this
gives a few advantages over the CNN:

- **It is causal by design.** The output for frame t only depends on frames up to t. Nothing
  from the future is needed, so the model can run while the audio is coming in.
- **Long memory at no extra cost.** The CNN only saw a few neighbouring frames. The GRU state
  can remember the background noise from the last second or more, which is exactly the
  information a noise estimator needs. It learns this instead of me hand-designing a noise
  tracker.
- **Constant cost per frame.** Each new frame costs one GRU step, whatever the length of the
  recording.
- **Easy to stream.** At inference time I pass the hidden state from one frame to the next.
  This gives exactly the same result as running the GRU over the whole sequence at once,
  which I check in the tests.

Compared with an LSTM, a GRU has two gates instead of three and no separate cell state, so it
has fewer parameters for the same size and is a bit faster. For a small real-time model that
matters more than the small accuracy differences reported between the two.

### Other changes from version 1

- **Features:** log power instead of linear magnitude. Speech energy spans a very large range,
  and the log brings quiet consonants and loud vowels to similar scales. Each frequency bin is
  normalised with its own mean and standard deviation from the training set, because low and
  high frequencies have very different levels.
- **Loss:** instead of comparing masks, I compare the enhanced magnitude `mask × noisy` with
  the clean magnitude, after compressing both with an exponent of 0.3. Comparing magnitudes
  automatically puts more weight on bins that carry energy. The compression stops loud
  low-frequency bins from dominating, so high-frequency speech sounds (s, f, t) still count.
- **One framing for everything:** 512-sample frames (32 ms), 256 hop, square-root Hann window
  for analysis and synthesis. The square-root Hann windows multiply to a Hann window, and Hann
  windows at 50 % overlap add up to exactly one, so the STFT reconstructs the input perfectly.
  Python and C++ use exactly the same framing.

### Training

- VoiceBank+DEMAND: 11,572 training recordings (5 % held out for validation), 824 test
  recordings from speakers and noise types not seen in training.
- Random 2-second segments, batch size 32, Adam with learning rate 1e-3, halved when the
  validation loss stopped improving, gradient clipping at 5.
- 30 epochs on a laptop CPU, about one minute each. Best validation loss at epoch 28.

![Training curve](docs/images/training_curve.png)

## Results

All 824 test recordings:

| Method | Real time | PESQ | STOI | SI-SDR (dB) |
|---|---|---|---|---|
| Noisy input | - | 1.97 | 0.921 | 8.4 |
| Wiener filter (classical DSP) | yes | 2.43 | 0.910 | 15.5 |
| Version 1: CNN | no | 2.43 | 0.909 | - |
| Version 2: GRU | yes | **2.68** | **0.935** | **17.1** |

PESQ predicts perceived speech quality (1 to 4.5), STOI predicts intelligibility (0 to 1),
and SI-SDR measures the signal-to-distortion ratio.

The GRU is better than both the Wiener filter and the CNN on every metric, while being the
only neural version that can run in real time. It is also the only method in the table that
improves intelligibility. The other two remove noise but slightly damage the speech in the
process.

![Spectrograms of a test recording: noisy, enhanced, clean](docs/images/spectrogram_example.png)

Example recordings: p232_003
[noisy](docs/audio/p232_003_noisy.wav), [enhanced](docs/audio/p232_003_enhanced.wav),
[clean](docs/audio/p232_003_clean.wav); p232_002
[noisy](docs/audio/p232_002_noisy.wav), [enhanced](docs/audio/p232_002_enhanced.wav),
[clean](docs/audio/p232_002_clean.wav).

## Running it in C++

ONNX models are stateless, but the GRU needs its state from the previous frame. So I export
the model with the state as an extra input and output:

```
inputs:  magnitude (1, 1, 257), state_in  (2, 1, 128)
outputs: mask      (1, 1, 257), state_out (2, 1, 128)
```

The C++ class `NeuralDenoiser` builds on the streaming STFT from my realtime-audio-dsp
library. For every new frame it computes the magnitudes, runs the model once with ONNX
Runtime, multiplies the spectrum by the mask and stores the new state for the next frame.
All tensors are created once and point to preallocated buffers, so nothing is allocated while
audio is being processed.

To check that the C++ version is really the same as the Python version, the export script
writes a reference input and output. A C++ test runs the same input with block sizes from 1
to 1024 samples and compares sample by sample. The maximum difference is 3.5e-7.

Measured on my laptop with `nad_enhance`, one thread:

| | |
|---|---|
| Latency | 32 ms (one frame) |
| Model call | 35 µs per frame, a new frame arrives every 16 ms |
| CPU load | 0.5 % of one core, no missed deadlines |

## How to run

```bash
# Python
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,data]"
python -m pytest -q

# train, evaluate, export (data/dataset/{train,test}/{clean,noisy}/*.wav)
python scripts/train.py --data data/dataset/train --out runs/gru --epochs 30
python scripts/evaluate.py --ckpt runs/gru/best.pt --data data/dataset/test --out results
python scripts/export_onnx.py --ckpt runs/gru/best.pt --out models/denoiser.onnx

# C++ (needs an ONNX Runtime release package)
cmake -S cpp -B cpp/build -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-<version>
cmake --build cpp/build -j
ctest --test-dir cpp/build --output-on-failure
./cpp/build/nad_enhance models/denoiser.onnx noisy.wav enhanced.wav
```

The dataset can be downloaded from Hugging Face (`JacobLinCool/VoiceBank-DEMAND-16k`) and
converted with `scripts/extract_dataset.py`. The trained model is included in `models/`, so
the C++ part can be tried without training.

The Python code is in `src/denoiser`, the scripts for training and evaluation in `scripts`,
the C++ inference in `cpp`. More detail on the theory and design decisions is in
[docs/technical_notes.md](docs/technical_notes.md).

## What I would try next

- **Phase:** keeping the noisy phase limits quality at low SNR. A complex mask, which also
  corrects the phase, would be the next step.
- **Latency:** 32 ms is fine for calls but too much for hearing aids. Shorter frames, or a
  long analysis window combined with a short synthesis window, would bring it down.
- **Embedded target:** quantise the model to int8 and run it on a microcontroller or DSP,
  then check how much quality is lost.
- **Data:** add reverberation and more noise types, and test on real recordings rather than
  only VoiceBank+DEMAND.
