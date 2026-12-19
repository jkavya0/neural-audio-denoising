
cmake_minimum_required(VERSION 3.16)

project(AudioDenoising LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ONNXRUNTIME_DIR
    "${CMAKE_SOURCE_DIR}/../external/onnxruntime-linux-x64-1.23.2"
)

# Find dependencies
find_package(PkgConfig REQUIRED)
pkg_check_modules(SNDFILE REQUIRED IMPORTED_TARGET sndfile)

# Main inference application
add_executable(audio_denoising
    src/inference.cpp
    src/audio_io.cpp
    src/stft.cpp
)

target_include_directories(audio_denoising PRIVATE
    "${ONNXRUNTIME_DIR}/include"
)

target_link_libraries(audio_denoising PRIVATE
    "${ONNXRUNTIME_DIR}/lib/libonnxruntime.so"
    PkgConfig::SNDFILE
)

target_link_libraries(audio_denoising PRIVATE
    "${ONNXRUNTIME_DIR}/lib/libonnxruntime.so"
    PkgConfig::SNDFILE
    PkgConfig::FFTW
)

set_target_properties(audio_denoising PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_DIR}/lib"
)

# WAV I/O test application
add_executable(test_audio_io
    src/test_audio_io.cpp
    src/audio_io.cpp
)

target_link_libraries(test_audio_io PRIVATE
    PkgConfig::SNDFILE
)

pkg_check_modules(FFTW REQUIRED IMPORTED_TARGET fftw3f)
