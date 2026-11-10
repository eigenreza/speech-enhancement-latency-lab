cmake_minimum_required(VERSION 3.20)
project(selab VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(SELAB_BUILD_TESTS "Build the C++ unit tests" ON)
option(SELAB_BUILD_PYTHON "Build the Python extension module" ON)
option(SELAB_BUILD_TOOLS "Build the streaming and benchmark tools" ON)
option(SELAB_AVX2 "Compile all C and C++ code for x86-64 CPUs with AVX2 and FMA" ON)
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime release folder (enables the neural processor)")

if(MSVC)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive->" /utf-8)
else()
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
endif()
if(SELAB_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
  if(MSVC)
    add_compile_options(/arch:AVX2)
  else()
    add_compile_options(-mavx2 -mfma)
  endif()
endif()

add_library(selab_core STATIC
  cpp/src/fft.cpp
  cpp/src/stft.cpp
  cpp/src/noise_tracker.cpp
  cpp/src/classic.cpp
  cpp/src/echo.cpp
  cpp/src/factory.cpp
  cpp/src/wav.cpp)
target_include_directories(selab_core PUBLIC cpp/include)

if(ONNXRUNTIME_ROOT)
  find_library(ONNXRUNTIME_LIB onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  target_sources(selab_core PRIVATE cpp/src/neural.cpp)
  target_include_directories(selab_core PUBLIC "${ONNXRUNTIME_ROOT}/include")
  target_link_libraries(selab_core PUBLIC "${ONNXRUNTIME_LIB}")
  target_compile_definitions(selab_core PUBLIC SELAB_WITH_ONNXRUNTIME)
  if(WIN32)
    set(SELAB_ORT_DLL "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll")
  endif()
endif()

# RNNoise reference model: pinned upstream source plus the published weights, which
# data.ps1 downloads into models/pretrained/.
set(RNNOISE_DATA_DIR "" CACHE PATH "Folder with rnnoise_data.c from the RNNoise model archive")
if(NOT RNNOISE_DATA_DIR)
  file(GLOB _rnnoise_data "${CMAKE_SOURCE_DIR}/models/pretrained/rnnoise_data-*/src")
  if(_rnnoise_data)
    list(GET _rnnoise_data 0 RNNOISE_DATA_DIR)
  endif()
endif()
if(RNNOISE_DATA_DIR)
  include(FetchContent)
  FetchContent_Declare(rnnoise
    URL https://github.com/xiph/rnnoise/archive/70f1d256acd4b34a572f999a05c87bf00b67730d.tar.gz
    URL_HASH SHA256=f61ee0b3f4c4cd337303e003d333357c5eaf25ef5d75a742109ee59e9a0a3932
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_GetProperties(rnnoise)
  if(NOT rnnoise_POPULATED)
    FetchContent_Populate(rnnoise)
  endif()
  set(_rn "${rnnoise_SOURCE_DIR}/src")
  add_library(rnnoise STATIC
    ${_rn}/denoise.c ${_rn}/rnn.c ${_rn}/pitch.c ${_rn}/kiss_fft.c ${_rn}/celt_lpc.c ${_rn}/nnet.c
    ${_rn}/nnet_default.c ${_rn}/parse_lpcnet_weights.c ${_rn}/rnnoise_tables.c
    "${RNNOISE_DATA_DIR}/rnnoise_data.c")
  target_include_directories(rnnoise PUBLIC "${rnnoise_SOURCE_DIR}/include" PRIVATE ${_rn} "${RNNOISE_DATA_DIR}")
  target_compile_definitions(rnnoise PRIVATE _USE_MATH_DEFINES)
  if(MSVC)
    target_compile_options(rnnoise PRIVATE /W0)
    if(SELAB_AVX2)
      # MSVC enables FMA code generation with /arch:AVX2 but does not define __FMA__,
      # which RNNoise checks before using fused multiply-add (GCC defines it with -mfma).
      target_compile_definitions(rnnoise PRIVATE __FMA__)
    endif()
  else()
    target_compile_options(rnnoise PRIVATE -w)
    target_link_libraries(rnnoise PRIVATE m)
  endif()
  target_sources(selab_core PRIVATE cpp/src/rnnoise_processor.cpp)
  target_link_libraries(selab_core PUBLIC rnnoise)
  target_compile_definitions(selab_core PUBLIC SELAB_WITH_RNNOISE)
endif()

# Copies the ONNX Runtime library next to a target on Windows.
function(selab_copy_runtime target)
  if(SELAB_ORT_DLL)
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${SELAB_ORT_DLL}" "$<TARGET_FILE_DIR:${target}>")
  endif()
endfunction()

if(SELAB_BUILD_TOOLS)
  add_executable(selab_stream cpp/tools/stream.cpp)
  target_link_libraries(selab_stream PRIVATE selab_core)
  add_executable(selab_bench cpp/tools/bench.cpp)
  target_link_libraries(selab_bench PRIVATE selab_core)
  if(WIN32)
    target_link_libraries(selab_bench PRIVATE psapi)
  else()
    find_package(Threads REQUIRED)
    target_link_libraries(selab_bench PRIVATE Threads::Threads)
  endif()
  selab_copy_runtime(selab_stream)
  selab_copy_runtime(selab_bench)
endif()

if(SELAB_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  add_executable(selab_tests
    cpp/tests/test_fft_stft.cpp
    cpp/tests/test_classic.cpp
    cpp/tests/test_echo.cpp
    cpp/tests/test_no_allocation.cpp
    cpp/tests/test_wav.cpp)
  target_link_libraries(selab_tests PRIVATE selab_core GTest::gtest_main)
  if(ONNXRUNTIME_ROOT)
    target_compile_definitions(selab_tests PRIVATE SELAB_TEST_MODEL_DIR="${CMAKE_SOURCE_DIR}/models")
  endif()
  selab_copy_runtime(selab_tests)
  add_test(NAME selab_tests COMMAND selab_tests)
endif()

if(SELAB_BUILD_PYTHON)
  find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core cpp/bindings/module.cpp)
  target_link_libraries(_core PRIVATE selab_core)
  set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/selab")
  selab_copy_runtime(_core)
endif()
