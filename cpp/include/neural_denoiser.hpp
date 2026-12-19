#pragma once

#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "rtdsp/stft.hpp"

namespace nad {

// Streaming neural noise reduction.
//
// The STFT framing, windowing and overlap-add come from rtdsp::StftProcessor (512-point
// frames, 256 hop, square-root Hann window), the same framing the model was trained with.
// For every frame, processSpectrum() takes the magnitudes, runs the ONNX model once to get a
// mask per frequency bin, and multiplies the spectrum by it. The GRU's hidden state is kept
// in a buffer and fed back in with the next frame, which is what lets a stateless ONNX model
// behave like a recurrent network over the whole stream.
//
// All ONNX Runtime tensors are created once over preallocated buffers, so processing a
// frame doesn't allocate memory.
class NeuralDenoiser : public rtdsp::StftProcessor {
public:
    // threads: ONNX Runtime intra-op threads. One is usually best for a model this small,
    // since a real-time audio thread shouldn't fan out work to a thread pool.
    explicit NeuralDenoiser(const std::string& modelPath, int threads = 1);

    std::size_t maskSize() const { return mag_.size(); }
    std::size_t stateSize() const { return stateIn_.size(); }

    // Time spent in the last model call and the running total, for profiling.
    double lastInferenceUs() const { return lastInferenceUs_; }
    double totalInferenceUs() const { return totalInferenceUs_; }
    std::size_t framesProcessed() const { return frames_; }

protected:
    void processSpectrum(std::complex<float>* bins, std::size_t numBins) override;
    void onReset() override;

private:
    Ort::Env env_;
    Ort::SessionOptions options_;
    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo memory_;
    Ort::RunOptions runOptions_;

    std::vector<float> mag_, mask_, stateIn_, stateOut_;
    std::vector<int64_t> frameShape_, stateShape_;
    std::vector<Ort::Value> inputs_, outputs_;

    double lastInferenceUs_ = 0.0;
    double totalInferenceUs_ = 0.0;
    std::size_t frames_ = 0;
};

} // namespace nad
