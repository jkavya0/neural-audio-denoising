
#include "audio_io.h"

#include <iostream>
#include <filesystem>
#include <stdexcept>

int main()
{
    try
    {
        const std::string input_path =
            "data/dataset/test/noisy/p257_199.wav";

        const std::string output_path =
            "results/cpp_audio_io_test.wav";

        AudioData audio = load_wav(input_path);

        double duration =
            static_cast<double>(audio.samples.size()) /
            (audio.sample_rate * audio.channels);

        std::cout << "WAV loaded successfully.\n";
        std::cout << "Sample rate: " << audio.sample_rate << " Hz\n";
        std::cout << "Channels: " << audio.channels << "\n";
        std::cout << "Samples: " << audio.samples.size() << "\n";
        std::cout << "Duration: " << duration << " seconds\n";

        if (audio.channels != 1)
        {
            throw std::runtime_error(
                "This test expects mono audio."
            );
        }

        std::filesystem::create_directories("results");

        save_wav(
            output_path,
            audio.samples,
            audio.sample_rate
        );

        std::cout << "\nWAV saved successfully: "
                  << output_path << "\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }

    return 0;
}
