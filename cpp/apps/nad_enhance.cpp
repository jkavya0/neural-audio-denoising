// Denoises a 16 kHz WAV file with the exported model, processing it in blocks like an
// audio callback would, and reports the real-time performance.
//
//   nad_enhance models/denoiser.onnx noisy.wav enhanced.wav [--block 128] [--threads 1]

#include <cstdio>
#include <cstring>
#include <string>

#include "neural_denoiser.hpp"
#include "rtdsp/block_runner.hpp"
#include "rtdsp/wav.hpp"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::puts("usage: nad_enhance model.onnx input.wav output.wav [--block N] [--threads N]");
        return 1;
    }
    std::size_t block = 128;
    int threads = 1;
    for (int i = 4; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--block") == 0) block = std::stoul(argv[i + 1]);
        else if (std::strcmp(argv[i], "--threads") == 0) threads = std::stoi(argv[i + 1]);
    }

    try {
        rtdsp::AudioBuffer in = rtdsp::readWav(argv[2]);
        if (in.sampleRate != 16000) throw std::runtime_error("the model expects 16 kHz audio");
        std::vector<float> x = rtdsp::toMono(in);

        nad::NeuralDenoiser denoiser(argv[1], threads);
        rtdsp::TimingStats stats;
        std::vector<float> y = rtdsp::runInBlocks(denoiser, x, block, 16000.0, &stats);

        // Remove the one-frame STFT latency so the output lines up with the input.
        const std::size_t d = denoiser.latency();
        std::vector<float> aligned(y.begin() + static_cast<std::ptrdiff_t>(std::min(d, y.size())), y.end());
        aligned.resize(y.size(), 0.0f);
        rtdsp::writeMonoWav(argv[3], aligned, 16000);

        const double audioSeconds = static_cast<double>(x.size()) / 16000.0;
        const double frames = static_cast<double>(denoiser.framesProcessed());
        std::printf("audio          : %.2f s, %zu STFT frames\n", audioSeconds, denoiser.framesProcessed());
        std::printf("latency        : %.1f ms (one 512-sample frame)\n", 1000.0 * static_cast<double>(d) / 16000.0);
        std::printf("model call     : %.1f us per frame on average (frame period 16 ms)\n",
                    frames > 0 ? denoiser.totalInferenceUs() / frames : 0.0);
        std::printf("block size     : %zu samples (%.1f ms)\n", stats.blockSize, stats.deadlineUs / 1000.0);
        std::printf("mean per block : %.1f us\n", stats.meanUs);
        std::printf("max per block  : %.1f us\n", stats.maxUs);
        std::printf("real-time load : %.2f %% of one core\n", 100.0 * stats.realTimeFactor());
        std::printf("deadline misses: %zu\n", stats.overruns);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
