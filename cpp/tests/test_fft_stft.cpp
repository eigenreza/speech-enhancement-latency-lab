#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <vector>

#include "selab/fft.hpp"
#include "selab/processor.hpp"

namespace {

std::vector<float> random_signal(size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> x(n);
    for (float& v : x) v = u(rng);
    return x;
}

}  // namespace

TEST(RealFft, CosineLandsInOneBin) {
    const int n = 64, bin = 5;
    selab::RealFft fft(n);
    std::vector<float> x(n);
    for (int i = 0; i < n; ++i) x[i] = float(std::cos(2.0 * 3.14159265358979 * bin * i / n));
    std::vector<std::complex<float>> spec(fft.bins());
    fft.forward(x.data(), spec.data());
    for (int k = 0; k < fft.bins(); ++k) {
        const float expected = k == bin ? n / 2.0f : 0.0f;
        EXPECT_NEAR(std::abs(spec[k]), expected, 1e-4f) << "bin " << k;
    }
}

TEST(RealFft, InverseUndoesForward) {
    for (int n : {8, 256, 512}) {
        selab::RealFft fft(n);
        const auto x = random_signal(n, 7);
        std::vector<std::complex<float>> spec(fft.bins());
        std::vector<float> y(n);
        fft.forward(x.data(), spec.data());
        fft.inverse(spec.data(), y.data());
        for (int i = 0; i < n; ++i) EXPECT_NEAR(y[i], x[i], 1e-5f);
    }
}

TEST(RealFft, RejectsNonPowerOfTwo) { EXPECT_THROW(selab::RealFft(320), std::invalid_argument); }

TEST(Stft, PerfectReconstructionWithoutProcessing) {
    const selab::StftConfig configs[] = {{16000, 320, 160, 512}, {16000, 512, 256, 512}, {48000, 960, 480, 1024}};
    for (const auto& cfg : configs) {
        selab::StftPassThrough chain(cfg);
        const int hop = cfg.hop, blocks = 200;
        const auto x = random_signal(static_cast<size_t>(hop) * blocks, 11);
        std::vector<float> y(x.size());
        for (int b = 0; b < blocks; ++b) chain.process(&x[size_t(b) * hop], &y[size_t(b) * hop]);
        const int d = chain.delay_samples();
        EXPECT_EQ(d, cfg.window - cfg.hop);
        double max_err = 0.0;
        for (size_t i = size_t(d) + cfg.window; i < x.size(); ++i) {
            max_err = std::max(max_err, std::abs(double(y[i]) - double(x[i - d])));
        }
        EXPECT_LT(max_err, 1e-5) << "window " << cfg.window;
    }
}
