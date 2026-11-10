#pragma once

#include <vector>

namespace selab {

// Noise power tracker based on minimum statistics (Martin, 2001), in a simplified form:
// fixed recursive smoothing of the noisy power spectrum, the minimum over a sliding
// window kept as `subwindows` sub-window minima, and a constant bias factor.
struct NoiseTrackerParams {
    float smoothing = 0.85f;     // recursive smoothing factor of the power spectrum
    float window_seconds = 1.5f; // length of the minimum search window
    int subwindows = 6;          // number of sub-windows in the search window
    float bias = 2.1f;           // makes the estimate unbiased for white noise (see tests)
};

class NoiseTracker {
public:
    NoiseTracker(int bins, float frames_per_second, const NoiseTrackerParams& params);

    // power: |Y|^2 per bin for the current frame. noise: tracked noise power per bin.
    void update(const float* power, float* noise);
    void reset();
    int subwindow_frames() const { return subwindow_frames_; }

private:
    int bins_;
    NoiseTrackerParams p_;
    int subwindow_frames_;
    int frame_in_subwindow_ = 0;
    int ring_pos_ = 0;
    bool first_ = true;
    std::vector<float> smoothed_;
    std::vector<float> current_min_;
    std::vector<float> ring_;  // subwindows x bins
};

}  // namespace selab
