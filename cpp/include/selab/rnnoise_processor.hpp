#pragma once

#include <vector>

#include "selab/processor.hpp"

struct DenoiseState;

namespace selab {

// RNNoise (Valin, 2018) with its published weights, behind the common streaming
// interface. It runs at 48 kHz on 10 ms frames. Its output lags the input by two frames
// (20 ms, measured by cross-correlation on clean speech), so with the 10 ms of input
// buffering the algorithmic latency is 30 ms.
class RnnoiseProcessor : public FrameProcessor {
public:
    static constexpr int kSampleRate = 48000;
    static constexpr int kHop = 480;

    RnnoiseProcessor();
    ~RnnoiseProcessor() override;
    RnnoiseProcessor(const RnnoiseProcessor&) = delete;
    RnnoiseProcessor& operator=(const RnnoiseProcessor&) = delete;

    int sample_rate() const override { return kSampleRate; }
    int hop() const override { return kHop; }
    int delay_samples() const override { return 2 * kHop; }
    int latency_samples() const override { return 3 * kHop; }
    void process(const float* in, float* out) override;
    void reset() override;

private:
    DenoiseState* state_;
    int frame_;
    std::vector<float> in_;
    std::vector<float> out_;
};

}  // namespace selab
