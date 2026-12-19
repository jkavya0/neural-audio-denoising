// Checks that the C++ streaming inference produces the same audio as the Python reference.
//
// scripts/export_onnx.py writes reference/input.wav and reference/expected.wav, where the
// expected output comes from ONNX Runtime run frame by frame in Python with the PyTorch STFT.
// If framing, windowing, the state handling or the mask application differ in C++, this
// comparison fails. It's also run with several block sizes, since the result must not
// depend on how the audio driver chunks the stream.

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "neural_denoiser.hpp"
#include "rtdsp/block_runner.hpp"
#include "rtdsp/wav.hpp"

int main(int argc, char** argv) {
    if (argc != 4) {
        std::puts("usage: test_parity model.onnx input.wav expected.wav");
        return 2;
    }
    try {
        const std::vector<float> x = rtdsp::toMono(rtdsp::readWav(argv[2]));
        const std::vector<float> expected = rtdsp::toMono(rtdsp::readWav(argv[3]));

        int failures = 0;
        for (std::size_t block : {1u, 64u, 128u, 333u, 1024u}) {
            nad::NeuralDenoiser denoiser(argv[1]);
            std::vector<float> y = rtdsp::runInBlocks(denoiser, x, block, 16000.0);
            const std::size_t d = denoiser.latency();

            // The streaming output is delayed by one frame; Python's offline output isn't.
            // The last frame of the Python output has no overlap partner, so skip it.
            double maxErr = 0.0;
            const std::size_t n = std::min(expected.size(), y.size() - d);
            const std::size_t end = n > 512 ? n - 512 : 0;
            for (std::size_t i = 0; i < end; ++i)
                maxErr = std::max(maxErr, static_cast<double>(std::abs(y[i + d] - expected[i])));

            const bool ok = maxErr < 1e-4;
            std::printf("[%s] block %4zu: max difference to Python %.2e\n", ok ? " OK " : "FAIL", block, maxErr);
            if (!ok) ++failures;
        }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
