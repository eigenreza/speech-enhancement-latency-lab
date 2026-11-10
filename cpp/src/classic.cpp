#include "selab/classic.hpp"

#include <algorithm>
#include <cmath>

namespace selab {

namespace {
constexpr float kEps = 1e-12f;
}

void spectral_subtraction_gain(const float* noisy_power, const float* noise_power, int bins,
                               float oversubtraction, float gain_floor, float* gain) {
    const float floor_power = gain_floor * gain_floor;
    for (int k = 0; k < bins; ++k) {
        const float g2 = 1.0f - oversubtraction * noise_power[k] / (noisy_power[k] + kEps);
        gain[k] = std::sqrt(std::max(g2, floor_power));
    }
}

float wiener_gain(float a_priori_snr, float gain_floor) {
    return std::max(a_priori_snr / (1.0f + a_priori_snr), gain_floor);
}

ClassicSuppressor::ClassicSuppressor(const StftConfig& stft, const ClassicParams& params)
    : stft_(stft),
      p_(params),
      tracker_(stft_.bins(), static_cast<float>(stft.sample_rate) / stft.hop, params.tracker),
      spectrum_(stft_.bins()),
      power_(stft_.bins()),
      noise_(stft_.bins()),
      gain_(stft_.bins()),
      prev_gain_(stft_.bins(), 1.0f),
      prev_posterior_snr_(stft_.bins(), 1.0f) {}

void ClassicSuppressor::reset() {
    stft_.reset();
    tracker_.reset();
    std::fill(prev_gain_.begin(), prev_gain_.end(), 1.0f);
    std::fill(prev_posterior_snr_.begin(), prev_posterior_snr_.end(), 1.0f);
}

void ClassicSuppressor::process(const float* in, float* out) {
    const int bins = stft_.bins();
    stft_.analyze(in, spectrum_.data());
    for (int k = 0; k < bins; ++k) power_[k] = std::norm(spectrum_[k]);
    tracker_.update(power_.data(), noise_.data());

    if (p_.rule == GainRule::kSpectralSubtraction) {
        spectral_subtraction_gain(power_.data(), noise_.data(), bins, p_.oversubtraction,
                                  p_.gain_floor, gain_.data());
    } else {
        // Decision-directed a priori SNR estimate (Ephraim and Malah, 1984).
        const float a = p_.dd_alpha;
        for (int k = 0; k < bins; ++k) {
            const float posterior = power_[k] / (noise_[k] + kEps);
            const float previous = prev_gain_[k] * prev_gain_[k] * prev_posterior_snr_[k];
            const float prior = a * previous + (1.0f - a) * std::max(posterior - 1.0f, 0.0f);
            gain_[k] = wiener_gain(prior, p_.gain_floor);
            prev_gain_[k] = gain_[k];
            prev_posterior_snr_[k] = posterior;
        }
    }

    for (int k = 0; k < bins; ++k) spectrum_[k] *= gain_[k];
    stft_.synthesize(spectrum_.data(), out);
}

}  // namespace selab
