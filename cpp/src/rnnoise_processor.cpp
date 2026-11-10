#include "selab/rnnoise_processor.hpp"

#include <rnnoise.h>

#include <stdexcept>

namespace selab {

namespace {
// RNNoise works on 16-bit sample values stored as floats.
constexpr float kScale = 32768.0f;
}

RnnoiseProcessor::RnnoiseProcessor()
    : state_(rnnoise_create(nullptr)), frame_(rnnoise_get_frame_size()), in_(frame_), out_(frame_) {
    if (!state_) throw std::runtime_error("rnnoise_create failed");
    if (frame_ != kHop) throw std::runtime_error("unexpected RNNoise frame size");
}

RnnoiseProcessor::~RnnoiseProcessor() { rnnoise_destroy(state_); }

void RnnoiseProcessor::reset() {
    rnnoise_destroy(state_);
    state_ = rnnoise_create(nullptr);
}

void RnnoiseProcessor::process(const float* in, float* out) {
    for (int i = 0; i < frame_; ++i) in_[i] = in[i] * kScale;
    rnnoise_process_frame(state_, out_.data(), in_.data());
    for (int i = 0; i < frame_; ++i) out[i] = out_[i] / kScale;
}

}  // namespace selab
