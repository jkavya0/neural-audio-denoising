
#include "audio_io.h"

#include <sndfile.h>

#include <stdexcept>
#include <iostream>

AudioData load_wav(const std::string& file_path)
{
    SF_INFO info{};
    SNDFILE* file = sf_open(file_path.c_str(), SFM_READ, &info);

    if (!file)
    {
        throw std::runtime_error(
            "Could not open WAV file: " + file_path
        );
    }

    std::vector<float> samples(
        static_cast<size_t>(info.frames) * info.channels
    );

    sf_count_t frames_read = sf_readf_float(
        file,
        samples.data(),
        info.frames
    );

    sf_close(file);

    if (frames_read != info.frames)
    {
        throw std::runtime_error("Incomplete WAV file read.");
    }

    AudioData audio;
    audio.samples = std::move(samples);
    audio.sample_rate = info.samplerate;
    audio.channels = info.channels;

    return audio;
}

void save_wav(
    const std::string& file_path,
    const std::vector<float>& samples,
    int sample_rate
)
{
    SF_INFO info{};
    info.samplerate = sample_rate;
    info.channels = 1;
    info.format = SF_FORMAT_WAV | SF_FORMAT_FLOAT;

    SNDFILE* file = sf_open(
        file_path.c_str(),
        SFM_WRITE,
        &info
    );

    if (!file)
    {
        throw std::runtime_error(
            "Could not create WAV file: " + file_path
        );
    }

    sf_count_t frames_written = sf_writef_float(
        file,
        samples.data(),
        samples.size()
    );

    sf_close(file);

    if (frames_written != static_cast<sf_count_t>(samples.size()))
    {
        throw std::runtime_error("Incomplete WAV file write.");
    }
}
