#include "selab/noise_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace selab {

namespace {
constexpr float kInf = std::numeric_limits<float>::infinity();
}

NoiseTracker::NoiseTracker(int bins, float frames_per_second, const NoiseTrackerParams& params)
    : bins_(bins),
      p_(params),
      subwindow_frames_(std::max(1, static_cast<int>(std::lround(
          params.window_seconds * frames_per_second / params.subwindows)))),
      smoothed_(bins, 0.0f),
      current_min_(bins, kInf),
      ring_(static_cast<size_t>(params.subwindows) * bins, kInf) {
    if (params.subwindows < 1) throw std::invalid_argument("subwindows must be >= 1");
}

void NoiseTracker::reset() {
    first_ = true;
    frame_in_subwindow_ = 0;
    ring_pos_ = 0;
    std::fill(current_min_.begin(), current_min_.end(), kInf);
    std::fill(ring_.begin(), ring_.end(), kInf);
}

void NoiseTracker::update(const float* power, float* noise) {
    const float a = p_.smoothing;
    for (int k = 0; k < bins_; ++k) {
        smoothed_[k] = first_ ? power[k] : a * smoothed_[k] + (1.0f - a) * power[k];
        current_min_[k] = std::min(current_min_[k], smoothed_[k]);
    }
    first_ = false;

    for (int k = 0; k < bins_; ++k) {
        float m = current_min_[k];
        for (int s = 0; s < p_.subwindows; ++s) m = std::min(m, ring_[s * bins_ + k]);
        noise[k] = p_.bias * m;
    }

    if (++frame_in_subwindow_ == subwindow_frames_) {
        float* slot = &ring_[static_cast<size_t>(ring_pos_) * bins_];
        std::copy(current_min_.begin(), current_min_.end(), slot);
        std::fill(current_min_.begin(), current_min_.end(), kInf);
        ring_pos_ = (ring_pos_ + 1) % p_.subwindows;
        frame_in_subwindow_ = 0;
    }
}

}  // namespace selab
