#pragma once

#include <complex>
#include <vector>

#include "selab/fft.hpp"

namespace selab {

// Frame layout shared by every frequency-domain method in the project.
// window: analysis length in samples. hop: samples consumed and produced per call.
// nfft: FFT size (power of two, >= window); the frame is zero-padded to nfft.
struct StftConfig {
    int sample_rate = 16000;
    int window = 320;
    int hop = 160;
    int nfft = 512;
};

// Streaming STFT analysis and overlap-add synthesis with square-root periodic Hann
// windows. With hop == window / 2 the chain reconstructs its input exactly, delayed by
// window - hop samples. Buffers are allocated in the constructor only.
class Stft {
public:
    explicit Stft(const StftConfig& config);

    const StftConfig& config() const { return cfg_; }
    int bins() const { return fft_.bins(); }
    // Delay from input to output in samples, not counting the hop of input buffering.
    int delay_samples() const { return cfg_.window - cfg_.hop; }
    // Algorithmic latency: one full window of audio must arrive before it is output.
    int latency_samples() const { return cfg_.window; }

    // Consumes hop() new samples and writes the spectrum of the current frame.
    void analyze(const float* in, std::complex<float>* spectrum);
    // Takes a (modified) spectrum and writes hop() output samples.
    void synthesize(const std::complex<float>* spectrum, float* out);
    void reset();

private:
    StftConfig cfg_;
    RealFft fft_;
    std::vector<float> window_;
    std::vector<float> input_;   // last `window` input samples
    std::vector<float> frame_;   // nfft samples, windowed and zero-padded
    std::vector<float> output_;  // overlap-add accumulator, `window` samples
};

}  // namespace selab
