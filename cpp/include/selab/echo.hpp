#pragma once

#include <complex>
#include <vector>

#include "selab/fft.hpp"
#include "selab/stft.hpp"

namespace selab {

struct EchoParams {
    int sample_rate = 16000;
    int block = 128;        // samples per call; the FFT size is 2 * block
    int partitions = 32;    // filter length = partitions * block samples (256 ms by default)
    float step = 0.5f;      // NLMS step size, 0 < step <= 1
    float far_smoothing = 0.9f;     // per-block smoothing of the far-end power per bin
    float far_active_db = -55.0f;   // far-end level (dBFS) below which the filter does not adapt
    // Double-talk detector: the level of the error (mic minus echo estimate) relative to
    // the echo estimate, in dB. With only echo at the mic this ratio stays near a typical
    // value set by the filter's accuracy; near-end speech lifts it. The typical value is
    // tracked as a slow average over blocks without double talk, and double talk is
    // declared when the ratio exceeds it by a margin.
    bool double_talk_detector = true;
    float dtd_margin_db = 10.0f;      // chosen on development-speaker scenarios
    float dtd_floor_smoothing = 0.02f; // per-block update weight of the typical ratio
    // While double talk is flagged, the typical ratio rises by this many dB per second. A
    // filter disturbed by undetected double talk (or by a change of the echo path) raises
    // the error, which would otherwise be read as double talk for good and stop adaptation.
    // 0 keeps the typical ratio fixed during double talk. Chosen on development scenarios.
    float dtd_recovery_db_per_s = 2.0f;
    int dtd_hold_blocks = 12;        // keep the decision for this many blocks
    // Residual-echo suppression post-filter.
    bool post_filter = true;
    float pf_overestimate = 2.0f;    // scales the residual-echo estimate
    float pf_gain_floor = 0.05f;     // lowest amplitude gain (-26 dB)
};

// Acoustic echo canceller for one microphone and one loudspeaker (far-end) signal.
//
// Linear stage: partitioned-block frequency-domain adaptive filter (overlap-save,
// constrained gradient, NLMS step normalized per frequency bin). It models the path from
// the loudspeaker signal to the microphone and subtracts the predicted echo.
// Post-filter: a spectral gain on the remaining signal. The residual echo in each bin is
// estimated as a leakage factor times the predicted echo power; the leakage factor is
// learned online from the correlation between the error and the echo estimate.
//
// process() consumes `block` mic and far-end samples and writes `block` output samples.
// All buffers are allocated in the constructor; process() does not allocate.
class EchoCanceller {
public:
    explicit EchoCanceller(const EchoParams& params);

    const EchoParams& params() const { return p_; }
    int block() const { return p_.block; }
    // Output delay in samples: 0 for the linear stage, one block with the post-filter.
    int delay_samples() const { return p_.post_filter ? p_.block : 0; }
    int latency_samples() const { return delay_samples() + p_.block; }

    void process(const float* mic, const float* far, float* out);
    void reset();

    // State after the last call, for analysis and tests.
    bool double_talk() const { return hold_ > 0; }
    bool adapted() const { return adapted_; }
    float leakage() const { return leakage_; }
    const float* linear_output() const { return error_.data(); }   // mic minus echo estimate
    const float* echo_estimate() const { return echo_.data(); }

private:
    void update_double_talk(bool far_active);
    void post_filter(float* out);

    EchoParams p_;
    int n_;     // FFT size
    int bins_;
    RealFft fft_;
    std::vector<float> far_buf_;                         // last 2 * block far-end samples
    std::vector<std::complex<float>> far_spec_;          // partitions x bins, ring buffer
    int head_ = 0;
    std::vector<std::complex<float>> weights_;           // partitions x bins
    std::vector<float> far_power_;                       // smoothed |X|^2 per bin
    std::vector<std::complex<float>> spec_;              // scratch spectrum
    std::vector<std::complex<float>> err_spec_;
    std::vector<float> time_;                            // scratch, n samples
    std::vector<float> echo_;                            // echo estimate, block samples
    std::vector<float> error_;                           // linear output, block samples
    bool adapted_ = false;

    // Double-talk detector state.
    float err_level_ = 0.0f;     // smoothed error power
    float echo_level_ = 0.0f;    // smoothed echo-estimate power
    float mic_level_ = 0.0f;     // smoothed mic power
    float floor_db_ = 0.0f;      // typical error-to-echo-estimate ratio without double talk
    bool floor_set_ = false;
    int hold_ = 0;

    // Post-filter state.
    Stft pf_error_;
    Stft pf_echo_;
    std::vector<std::complex<float>> pf_e_;
    std::vector<std::complex<float>> pf_y_;
    std::vector<float> pf_e_pow_;
    std::vector<float> pf_y_pow_;
    double pf_ey_ = 0.0;
    double pf_yy_ = 0.0;
    float leakage_ = 0.5f;
};

}  // namespace selab
