#pragma once

#include <complex>
#include <vector>

#include "selab/noise_tracker.hpp"
#include "selab/processor.hpp"
#include "selab/stft.hpp"

namespace selab {

enum class GainRule { kSpectralSubtraction, kWiener };

struct ClassicParams {
    GainRule rule = GainRule::kWiener;
    NoiseTrackerParams tracker;
    float oversubtraction = 2.0f;  // spectral subtraction: noise is scaled by this factor
    float dd_alpha = 0.98f;        // Wiener: weight of the previous frame in the a priori SNR
    float gain_floor = 0.1f;       // lowest amplitude gain, shared by both rules
};

// Spectral gain rules on one frame. Inputs are per-bin powers; output is amplitude gain.
// Kept free of state so tests can check them against closed-form values.
void spectral_subtraction_gain(const float* noisy_power, const float* noise_power, int bins,
                               float oversubtraction, float gain_floor, float* gain);
float wiener_gain(float a_priori_snr, float gain_floor);

// Classic single-channel noise suppressor: STFT, noise tracker, gain rule, overlap-add.
// process() takes and returns exactly hop samples and does not allocate or lock.
class ClassicSuppressor : public FrameProcessor {
public:
    ClassicSuppressor(const StftConfig& stft, const ClassicParams& params);

    int sample_rate() const override { return stft_.config().sample_rate; }
    int hop() const override { return stft_.config().hop; }
    int delay_samples() const override { return stft_.delay_samples(); }
    int latency_samples() const override { return stft_.latency_samples(); }

    void process(const float* in, float* out) override;
    void reset() override;

private:
    Stft stft_;
    ClassicParams p_;
    NoiseTracker tracker_;
    std::vector<std::complex<float>> spectrum_;
    std::vector<float> power_;
    std::vector<float> noise_;
    std::vector<float> gain_;
    std::vector<float> prev_gain_;
    std::vector<float> prev_posterior_snr_;
};

}  // namespace selab
