#include "stft.h"

#include <fftw3.h>
#include <cmath>
#include <stdexcept>

std::vector<std::vector<Complex>> compute_stft(
    const std::vector<float>& audio
)
{
    constexpr int N_FFT = 512;
    constexpr int HOP_LENGTH = 128;
    constexpr int NUM_BINS = N_FFT / 2 + 1;

    if (audio.empty())
        throw std::invalid_argument("Audio is empty.");

    const int num_frames =
        static_cast<int>(audio.size()) / HOP_LENGTH + 1;

    // Centered zero-padding, matching librosa.stft
    std::vector<float> padded(audio.size() + N_FFT, 0.0f);

    for (size_t i = 0; i < audio.size(); ++i)
        padded[i + N_FFT / 2] = audio[i];

    std::vector<std::vector<Complex>> result(
        NUM_BINS,
        std::vector<Complex>(num_frames)
    );

    float* input = fftwf_alloc_real(N_FFT);
    fftwf_complex* output = fftwf_alloc_complex(NUM_BINS);

    if (!input || !output)
    {
        fftwf_free(input);
        fftwf_free(output);
        throw std::runtime_error("FFTW allocation failed.");
    }

    fftwf_plan plan = fftwf_plan_dft_r2c_1d(
        N_FFT, input, output, FFTW_ESTIMATE
    );

    if (!plan)
    {
        fftwf_free(input);
        fftwf_free(output);
        throw std::runtime_error("FFTW plan creation failed.");
    }

    constexpr float PI = 3.14159265358979323846f;

    // Periodic Hann window
    std::vector<float> window(N_FFT);

    for (int i = 0; i < N_FFT; ++i)
        window[i] = 0.5f - 0.5f * std::cos(2.0f * PI * i / N_FFT);

    for (int frame = 0; frame < num_frames; ++frame)
    {
        const int offset = frame * HOP_LENGTH;

        for (int i = 0; i < N_FFT; ++i)
            input[i] = padded[offset + i] * window[i];

        fftwf_execute(plan);

        for (int bin = 0; bin < NUM_BINS; ++bin)
        {
            result[bin][frame] = Complex(
                output[bin][0],
                output[bin][1]
            );
        }
    }

    fftwf_destroy_plan(plan);
    fftwf_free(input);
    fftwf_free(output);

    return result;
}
