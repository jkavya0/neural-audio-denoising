#ifndef STFT_H
#define STFT_H

#include <complex>
#include <vector>

using Complex = std::complex<float>;

std::vector<std::vector<Complex>> compute_stft(
    const std::vector<float>& audio
);

#endif
