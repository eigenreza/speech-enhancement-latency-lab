#pragma once

#include <complex>
#include <vector>

#include "selab/stft.hpp"

namespace selab {

// Common streaming interface: every method consumes and produces hop() samples per call
// at a sample rate fixed at construction. Implementations do not allocate in process().
class FrameProcessor {
public:
    virtual ~FrameProcessor() = default;
    virtual int sample_rate() const = 0;
    virtual int hop() const = 0;
    // Samples between an input sample and the matching output sample.
    virtual int delay_samples() const = 0;
    // Algorithmic latency: frame length plus look-ahead, in samples.
    virtual int latency_samples() const = 0;
    virtual void process(const float* in, float* out) = 0;
    virtual void reset() = 0;
};

// STFT analysis and synthesis with no processing in between.
class StftPassThrough : public FrameProcessor {
public:
    explicit StftPassThrough(const StftConfig& config) : stft_(config), spectrum_(stft_.bins()) {}
    int sample_rate() const override { return stft_.config().sample_rate; }
    int hop() const override { return stft_.config().hop; }
    int delay_samples() const override { return stft_.delay_samples(); }
    int latency_samples() const override { return stft_.latency_samples(); }
    void process(const float* in, float* out) override {
        stft_.analyze(in, spectrum_.data());
        stft_.synthesize(spectrum_.data(), out);
    }
    void reset() override { stft_.reset(); }

private:
    Stft stft_;
    std::vector<std::complex<float>> spectrum_;
};

}  // namespace selab
