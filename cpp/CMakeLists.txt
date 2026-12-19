cmake_minimum_required(VERSION 3.16)
project(neural_denoiser_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ONNX Runtime: point ONNXRUNTIME_ROOT at an extracted release package
# (https://github.com/microsoft/onnxruntime/releases, e.g. onnxruntime-linux-x64-1.20.1).
set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to an ONNX Runtime release package")
find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h HINTS ${ONNXRUNTIME_ROOT}/include REQUIRED)
find_library(ORT_LIBRARY NAMES onnxruntime HINTS ${ONNXRUNTIME_ROOT}/lib REQUIRED)
message(STATUS "ONNX Runtime: ${ORT_LIBRARY}")

# STFT / overlap-add engine, WAV I/O and timing come from the realtime-audio-dsp project.
# To use a local checkout instead: -DFETCHCONTENT_SOURCE_DIR_RTDSP=/path/to/realtime-audio-dsp
include(FetchContent)
set(RTDSP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(RTDSP_BUILD_APPS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(rtdsp
    GIT_REPOSITORY https://github.com/jkavya0/realtime-audio-dsp.git
    GIT_TAG f5a74cec6735cf4bac4a45186525400f7154acd1
)
FetchContent_MakeAvailable(rtdsp)

if(MSVC)
    set(NAD_WARNINGS /W4)
else()
    set(NAD_WARNINGS -Wall -Wextra -Wpedantic)
endif()

add_library(neural_denoiser src/neural_denoiser.cpp)
target_include_directories(neural_denoiser PUBLIC include ${ORT_INCLUDE_DIR})
target_link_libraries(neural_denoiser PUBLIC rtdsp ${ORT_LIBRARY})
target_compile_options(neural_denoiser PRIVATE ${NAD_WARNINGS})

add_executable(nad_enhance apps/nad_enhance.cpp)
target_link_libraries(nad_enhance PRIVATE neural_denoiser)
target_compile_options(nad_enhance PRIVATE ${NAD_WARNINGS})

enable_testing()
add_executable(test_parity tests/test_parity.cpp)
target_link_libraries(test_parity PRIVATE neural_denoiser)

# Compares the C++ output with the Python/ONNX reference written by scripts/export_onnx.py.
set(NAD_MODEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../models" CACHE PATH "Folder with denoiser.onnx and reference/")
add_test(NAME cpp_matches_python
         COMMAND test_parity ${NAD_MODEL_DIR}/denoiser.onnx ${NAD_MODEL_DIR}/reference/input.wav
                 ${NAD_MODEL_DIR}/reference/expected.wav)
