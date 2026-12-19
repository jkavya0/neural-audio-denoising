#ifndef AUDIO_IO_H
#define AUDIO_IO_H

#include <string>
#include <vector>

struct AudioData
{
    std::vector<float> samples;
    int sample_rate;
    int channels;
};

AudioData load_wav(const std::string& file_path);

void save_wav(
    const std::string& file_path,
    const std::vector<float>& samples,
    int sample_rate
);

#endif
