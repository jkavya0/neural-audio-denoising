#include "neural_denoiser.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace nad {

namespace {

constexpr std::size_t kFrameSize = 512;
const char* kInputNames[] = {"magnitude", "state_in"};
const char* kOutputNames[] = {"mask", "state_out"};

std::vector<int64_t> inputShape(Ort::Session& s, std::size_t index) {
    return s.GetInputTypeInfo(index).GetTensorTypeAndShapeInfo().GetShape();
}

std::size_t elementCount(const std::vector<int64_t>& shape) {
    std::size_t n = 1;
    for (int64_t d : shape) {
        if (d <= 0) throw std::runtime_error("model has a dynamic or empty input dimension");
        n *= static_cast<std::size_t>(d);
    }
    return n;
}

#ifdef _WIN32
std::wstring toOrtPath(const std::string& s) { return std::wstring(s.begin(), s.end()); }
#else
const std::string& toOrtPath(const std::string& s) { return s; }
#endif

} // namespace

NeuralDenoiser::NeuralDenoiser(const std::string& modelPath, int threads)
    : rtdsp::StftProcessor(kFrameSize),
      env_(ORT_LOGGING_LEVEL_WARNING, "neural_denoiser"),
      memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    options_.SetIntraOpNumThreads(threads);
    options_.SetInterOpNumThreads(1);
    options_.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = std::make_unique<Ort::Session>(env_, toOrtPath(modelPath).c_str(), options_);

    // Read the tensor shapes from the model instead of hard-coding them, so a model trained
    // with a different hidden size works without changing this code.
    frameShape_ = inputShape(*session_, 0);  // (1, 1, bins)
    stateShape_ = inputShape(*session_, 1);  // (layers, 1, hidden)
    const std::size_t bins = elementCount(frameShape_);
    if (bins != StftProcessor::numBins())
        throw std::runtime_error("model expects " + std::to_string(bins) + " bins, STFT gives " +
                                 std::to_string(StftProcessor::numBins()));

    mag_.assign(bins, 0.0f);
    mask_.assign(bins, 1.0f);
    stateIn_.assign(elementCount(stateShape_), 0.0f);
    stateOut_.assign(stateIn_.size(), 0.0f);

    // Tensors that point straight at our buffers: ONNX Runtime reads inputs from them and
    // writes outputs into them, without any copies or allocations per frame.
    inputs_.push_back(Ort::Value::CreateTensor<float>(memory_, mag_.data(), mag_.size(), frameShape_.data(), frameShape_.size()));
    inputs_.push_back(Ort::Value::CreateTensor<float>(memory_, stateIn_.data(), stateIn_.size(), stateShape_.data(), stateShape_.size()));
    outputs_.push_back(Ort::Value::CreateTensor<float>(memory_, mask_.data(), mask_.size(), frameShape_.data(), frameShape_.size()));
    outputs_.push_back(Ort::Value::CreateTensor<float>(memory_, stateOut_.data(), stateOut_.size(), stateShape_.data(), stateShape_.size()));
}

void NeuralDenoiser::onReset() {
    std::fill(stateIn_.begin(), stateIn_.end(), 0.0f);
    std::fill(stateOut_.begin(), stateOut_.end(), 0.0f);
    std::fill(mask_.begin(), mask_.end(), 1.0f);
    frames_ = 0;
    totalInferenceUs_ = lastInferenceUs_ = 0.0;
}

void NeuralDenoiser::processSpectrum(std::complex<float>* bins, std::size_t numBins) {
    for (std::size_t k = 0; k < numBins; ++k) mag_[k] = std::abs(bins[k]);

    const auto t0 = std::chrono::steady_clock::now();
    session_->Run(runOptions_, kInputNames, inputs_.data(), inputs_.size(), kOutputNames, outputs_.data(),
                  outputs_.size());
    lastInferenceUs_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    totalInferenceUs_ += lastInferenceUs_;
    ++frames_;

    // The mask scales magnitude only; multiplying the complex bin keeps the noisy phase.
    for (std::size_t k = 0; k < numBins; ++k) bins[k] *= mask_[k];

    // The new state becomes the input for the next frame.
    std::copy(stateOut_.begin(), stateOut_.end(), stateIn_.begin());
}

} // namespace nad
