# Real-time behavior

## Latency budget

Algorithmic latency is the time from a sample entering the processor to the same sample leaving it, counting the block that must be buffered before processing starts. It excludes audio driver buffers and compute time.

| Method | Window or block | Look-ahead | Algorithmic latency |
|---|---|---|---|
| Spectral subtraction, Wiener filter, small neural model | 20 ms window, 10 ms hop | none | 20 ms |
| RNNoise | 20 ms window, 10 ms hop | output lags by 2 frames (measured) | 30 ms |
| DeepFilterNet3 | 20 ms window, 10 ms hop | 2 frames | 40 ms |
| Echo canceller, adaptive filter | 8 ms block | none | 8 ms |
| Echo canceller with post-filter | 8 ms block, 16 ms post-filter window | none | 16 ms |

For an STFT with 50% overlap the latency equals the window length: the output of one hop is complete only once the next half window has arrived. A shorter window lowers latency but coarsens the frequency resolution available to the noise estimate and the gains.

## Cost

Each per-frame number comes from `selab_bench`: one method, one thread pinned to one core at raised priority, 500 warm-up frames, then 20,000 frames of noise, timed one call at a time. The real-time factor is the mean processing time per frame divided by the frame's duration; 0.01 means one percent of one core.

<!-- table:cost:start -->
CPU: 11th Gen Intel(R) Core(TM) i7-1165G7 @ 2.80GHz. One thread pinned to one core, Release, AVX2 and FMA enabled for all C and C++ code. Median of 5 runs of 20,000 frames each.

| Method | Sample rate | Hop | Latency (ms) | Mean per frame (µs) | 99th percentile (µs) | Real-time factor | Peak memory (MB) | Parameters | Model file (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Spectral subtraction | 16 kHz | 160 | 20 | 14.2 | 25.2 | 0.00142 | 8.7 | none | none |
| Wiener filter | 16 kHz | 160 | 20 | 18.2 | 33.6 | 0.00182 | 8.7 | none | none |
| Small neural model (this project) | 16 kHz | 160 | 20 | 103.7 | 205.0 | 0.01037 | 34.0 | 544,323 | 2.18 |
| RNNoise | 48 kHz | 480 | 30 | 851.7 | 2668.3 | 0.08517 | 21.4 | 2,888,225 | n/a |
| DeepFilterNet3 | 48 kHz | 480 | 40 | n/a | n/a | 0.02770 | n/a | 950,385 | 8.59 |
| Echo canceller, adaptive filter | 16 kHz | 128 | 8 | 211.4 | 412.5 | 0.02642 | 8.7 | none | none |
| Echo canceller with post-filter | 16 kHz | 128 | 16 | 218.7 | 421.8 | 0.02733 | 8.7 | none | none |

DeepFilterNet3: real-time factor measured offline over whole files with ONNX Runtime on one thread (a lower bound on streaming cost); no per-frame numbers. RNNoise model size: the weights are compiled into the library.
<!-- table:cost:end -->

Peak memory is the peak working set of the whole benchmark process, so it includes the C++ runtime and, for the neural model, ONNX Runtime itself. The 99th percentile shows the occasional slow frame that a real-time system must budget for; on a laptop it includes operating-system interruptions.

## Embedded-style discipline

- Sample rate, block size and every buffer are fixed at construction. `process()` touches only preallocated memory, takes no locks, and does the same amount of work every call.
- A GoogleTest case replaces the global `operator new` and `delete` with counting versions, switches counting on only around `process()`, and fails if any of the classic processors or the echo canceller allocates.
- The FFT is a radix-2 implementation with precomputed twiddles and bit-reversal tables; no external DSP library is needed.
- The neural processor binds its ONNX Runtime input and output tensors to preallocated buffers once. The wrapper itself does not allocate per frame; ONNX Runtime reuses memory from its own arena, which the counting test cannot observe.
- Builds are deterministic in output: the same input gives the same output on every run.

## Build settings

Release builds with AVX2 and FMA enabled for all C and C++ code (`/arch:AVX2` with MSVC, `-mavx2 -mfma` with GCC or Clang), switchable with the CMake option `SELAB_AVX2`. RNNoise selects its vectorized kernels from the same compiler flags, as its upstream build does.
