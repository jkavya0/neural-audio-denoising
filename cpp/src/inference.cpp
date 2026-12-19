
#include "audio_io.h"

#include <onnxruntime_cxx_api.h>

#include <iostream>
#include <vector>
#include <array>
#include <stdexcept>
#include "stft.h"

int main(int argc, char* argv[])
{
    try
    {
        if (argc < 2)
        {
            std::cerr << "Usage: ./audio_denoising <input.wav>\n";
            return 1;
        }

        // 1. Load noisy WAV audio
        AudioData audio = load_wav(argv[1]);

        auto stft = compute_stft(audio.samples);

        std::cout << "STFT frequency bins: " << stft.size() << "\n";
        std::cout << "STFT time frames: " << stft[0].size() << "\n";

        std::cout << "Audio loaded successfully.\n";
        std::cout << "Sample rate: " << audio.sample_rate << " Hz\n";
        std::cout << "Channels: " << audio.channels << "\n";
        std::cout << "Samples: " << audio.samples.size() << "\n";

        if (audio.sample_rate != 16000 || audio.channels != 1)
        {
            throw std::runtime_error(
                "Expected mono audio at 16 kHz."
            );
        }

        // 2. Initialize ONNX Runtime
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "AudioDenoising");

        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);

        Ort::Session session(
            env,
            "models/denoising_model.onnx",
            options
        );

        // 3. Temporary input until STFT preprocessing is connected
        std::array<int64_t, 4> shape = {1, 1, 257, 251};
        std::vector<float> input_data(257 * 251, 0.0f);

        auto memory_info = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator,
            OrtMemTypeDefault
        );

        auto input_tensor = Ort::Value::CreateTensor<float>(
            memory_info,
            input_data.data(),
            input_data.size(),
            shape.data(),
            shape.size()
        );

        Ort::AllocatorWithDefaultOptions allocator;

        auto input_name = session.GetInputNameAllocated(0, allocator);
        auto output_name = session.GetOutputNameAllocated(0, allocator);

        const char* input_names[] = {input_name.get()};
        const char* output_names[] = {output_name.get()};

        // 4. Run model inference
        auto outputs = session.Run(
            Ort::RunOptions{nullptr},
            input_names,
            &input_tensor,
            1,
            output_names,
            1
        );

        std::cout << "ONNX inference completed successfully.\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }
}
