#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <vector>

#include "selab/classic.hpp"
#include "selab/noise_tracker.hpp"
#include "selab/stft.hpp"

namespace {

constexpr double kPi = 3.14159265358979323846;

double db(double x) { return 10.0 * std::log10(x); }

// Runs a signal through STFT analysis and the noise tracker. Returns, per frame, the
// median over bins of the tracked noise power (the outermost bins are left out).
std::vector<double> track(const std::vector<float>& x, const selab::StftConfig& cfg,
                          const selab::NoiseTrackerParams& params) {
    selab::Stft stft(cfg);
    selab::NoiseTracker tracker(stft.bins(), float(cfg.sample_rate) / cfg.hop, params);
    std::vector<std::complex<float>> spec(stft.bins());
    std::vector<float> power(stft.bins()), noise(stft.bins());
    std::vector<double> out;
    for (size_t start = 0; start + cfg.hop <= x.size(); start += cfg.hop) {
        stft.analyze(&x[start], spec.data());
        for (int k = 0; k < stft.bins(); ++k) power[k] = std::norm(spec[k]);
        tracker.update(power.data(), noise.data());
        std::vector<float> inner(noise.begin() + 4, noise.end() - 4);
        std::nth_element(inner.begin(), inner.begin() + inner.size() / 2, inner.end());
        out.push_back(inner[inner.size() / 2]);
    }
    return out;
}

std::vector<float> white_noise(size_t n, float sigma, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.0f, sigma);
    std::vector<float> x(n);
    for (float& v : x) v = g(rng);
    return x;
}

// Expected periodogram of white noise with variance sigma^2: sigma^2 times the sum of the
// squared analysis window, which is window / 2 for a square-root Hann window.
double expected_noise_power(float sigma, const selab::StftConfig& cfg) {
    return double(sigma) * sigma * cfg.window / 2.0;
}

}  // namespace

TEST(GainRules, WienerClosedForm) {
    EXPECT_NEAR(selab::wiener_gain(1.0f, 0.0f), 0.5f, 1e-6f);
    EXPECT_NEAR(selab::wiener_gain(9.0f, 0.0f), 0.9f, 1e-6f);
    EXPECT_NEAR(selab::wiener_gain(0.0f, 0.1f), 0.1f, 1e-6f);
    EXPECT_NEAR(selab::wiener_gain(0.01f, 0.1f), 0.1f, 1e-6f);
}

TEST(GainRules, SpectralSubtractionClosedForm) {
    const float noisy[3] = {4.0f, 1.0f, 100.0f};
    const float noise[3] = {1.0f, 1.0f, 1.0f};
    float gain[3];
    selab::spectral_subtraction_gain(noisy, noise, 3, 2.0f, 0.1f, gain);
    EXPECT_NEAR(gain[0], std::sqrt(0.5f), 1e-5f);  // 1 - 2 * 1/4
    EXPECT_NEAR(gain[1], 0.1f, 1e-6f);             // below the floor
    EXPECT_NEAR(gain[2], std::sqrt(0.98f), 1e-5f);
}

TEST(NoiseTracker, EstimatesStationaryWhiteNoiseLevel) {
    const selab::StftConfig cfg;
    const float sigma = 0.05f;
    const auto x = white_noise(size_t(cfg.sample_rate) * 6, sigma, 3);
    const auto tracked = track(x, cfg, {});
    const double expected = expected_noise_power(sigma, cfg);
    for (size_t f = tracked.size() / 2; f < tracked.size(); f += 20) {
        EXPECT_NEAR(db(tracked[f] / expected), 0.0, 2.0) << "frame " << f;
    }
}

TEST(NoiseTracker, IgnoresShortLoudBurst) {
    const selab::StftConfig cfg;
    const float sigma = 0.02f;
    auto x = white_noise(size_t(cfg.sample_rate) * 6, sigma, 5);
    const auto burst = white_noise(size_t(cfg.sample_rate) * 4 / 10, sigma * 30.0f, 6);
    // A 0.4 s burst of tone plus noise, about 30 dB above the background, at 3 s.
    for (size_t i = 0; i < burst.size(); ++i) {
        x[size_t(cfg.sample_rate) * 3 + i] += 0.6f * float(std::sin(2.0 * kPi * 440.0 * i / cfg.sample_rate)) + burst[i];
    }
    const auto tracked = track(x, cfg, {});
    const double expected = expected_noise_power(sigma, cfg);
    for (size_t f = 200; f < tracked.size(); ++f) EXPECT_LT(db(tracked[f] / expected), 3.0) << "frame " << f;
}

TEST(NoiseTracker, FollowsDropInNoiseLevelWithinSearchWindow) {
    const selab::StftConfig cfg;
    auto x = white_noise(size_t(cfg.sample_rate) * 8, 0.1f, 9);
    const auto quiet = white_noise(size_t(cfg.sample_rate) * 4, 0.01f, 10);
    std::copy(quiet.begin(), quiet.end(), x.begin() + size_t(cfg.sample_rate) * 4);
    const selab::NoiseTrackerParams params;
    const auto tracked = track(x, cfg, params);
    const double frames_per_s = double(cfg.sample_rate) / cfg.hop;
    // One search window plus one sub-window after the drop, the estimate has followed it.
    const size_t settle =
        size_t(frames_per_s * (4.0 + params.window_seconds * (1.0 + 1.0 / params.subwindows))) + 2;
    const double expected = expected_noise_power(0.01f, cfg);
    for (size_t f = settle; f < tracked.size(); ++f) EXPECT_NEAR(db(tracked[f] / expected), 0.0, 2.0);
}

// Output-to-input energy ratio on white noise, measured after the tracker has settled.
double noise_only_attenuation_db(const selab::ClassicParams& p) {
    selab::ClassicSuppressor ns(selab::StftConfig{}, p);
    const int hop = ns.hop();
    const auto x = white_noise(16000 * 6, 0.05f, 21);
    std::vector<float> y(x.size());
    for (size_t s = 0; s + hop <= x.size(); s += hop) ns.process(&x[s], &y[s]);
    double in_e = 0.0, out_e = 0.0;
    for (size_t i = 16000 * 3; i < x.size(); ++i) {
        in_e += double(x[i]) * x[i];
        out_e += double(y[i]) * y[i];
    }
    return db(out_e / in_e);
}

TEST(ClassicSuppressor, WienerPullsNoiseOnlyInputToTheGainFloor) {
    selab::ClassicParams p;
    p.rule = selab::GainRule::kWiener;
    // The a priori SNR stays near zero on noise alone, so the gain sits at the floor
    // (0.1, which is -20 dB) except for occasional bins.
    const double att = noise_only_attenuation_db(p);
    EXPECT_LT(att, -15.0);
    EXPECT_GT(att, -20.5);
}

TEST(ClassicSuppressor, SpectralSubtractionResidualMatchesTheory) {
    selab::ClassicParams p;
    p.rule = selab::GainRule::kSpectralSubtraction;
    // For Gaussian noise each periodogram bin is exponential with mean N. Power
    // subtraction with factor a and floor b keeps E[max(P - aN, b^2 P)] of the energy,
    // which with t = a / (1 - b^2) is exp(-t)(t + 1 - a) + b^2 (1 - exp(-t)(t + 1)), times N.
    const double a = p.oversubtraction, b2 = double(p.gain_floor) * p.gain_floor;
    const double t = a / (1.0 - b2);
    const double kept = std::exp(-t) * (t + 1.0 - a) + b2 * (1.0 - std::exp(-t) * (t + 1.0));
    EXPECT_NEAR(noise_only_attenuation_db(p), db(kept), 1.5);
}

TEST(ClassicSuppressor, KeepsIntermittentToneInWeakNoise) {
    selab::ClassicSuppressor ns(selab::StftConfig{}, selab::ClassicParams{});
    const int hop = ns.hop();
    const size_t gate = 16000 * 6 / 10;  // 0.6 s on, 0.6 s off, like speech and pauses
    auto x = white_noise(16000 * 6, 0.001f, 8);
    for (size_t i = 0; i < x.size(); ++i) {
        if ((i / gate) % 2 == 1) x[i] += 0.3f * float(std::sin(2.0 * kPi * 1000.0 * i / 16000.0));
    }
    std::vector<float> y(x.size());
    for (size_t s = 0; s + hop <= x.size(); s += hop) ns.process(&x[s], &y[s]);
    const size_t d = size_t(ns.delay_samples());
    double in_e = 0.0, out_e = 0.0;
    for (size_t i = 3 * gate; i + d < x.size(); ++i) {
        const size_t pos = i % (2 * gate);
        if (pos < gate + 16000 / 10) continue;  // skip pauses and the first 100 ms of each tone
        in_e += double(x[i]) * x[i];
        out_e += double(y[i + d]) * y[i + d];
    }
    EXPECT_NEAR(db(out_e / in_e), 0.0, 0.5);
}
