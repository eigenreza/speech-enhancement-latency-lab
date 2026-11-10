#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "selab/echo.hpp"

namespace {

double db(double x) { return 10.0 * std::log10(x); }

std::vector<float> noise(size_t n, float sigma, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.0f, sigma);
    std::vector<float> x(n);
    for (float& v : x) v = g(rng);
    return x;
}

// A synthetic room-like echo path: 2 ms of bulk delay, then an exponentially decaying
// random tail (60 dB decay over 100 ms), scaled to about -6 dB of echo return loss.
std::vector<float> echo_path(unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.0f, 1.0f);
    const int delay = 32, length = 1600;
    std::vector<float> h(delay + length, 0.0f);
    double energy = 0.0;
    for (int i = 0; i < length; ++i) {
        h[delay + i] = g(rng) * float(std::pow(10.0, -3.0 * i / length));
        energy += double(h[delay + i]) * h[delay + i];
    }
    const float scale = float(std::sqrt(0.25 / energy));
    for (float& v : h) v *= scale;
    return h;
}

std::vector<float> convolve(const std::vector<float>& x, const std::vector<float>& h) {
    std::vector<float> y(x.size(), 0.0f);
    for (size_t n = 0; n < x.size(); ++n) {
        double acc = 0.0;
        const size_t kmax = std::min(h.size(), n + 1);
        for (size_t k = 0; k < kmax; ++k) acc += double(h[k]) * x[n - k];
        y[n] = float(acc);
    }
    return y;
}

struct Run {
    std::vector<float> linear;  // mic minus echo estimate
    std::vector<float> output;  // canceller output (aligned to the mic)
    std::vector<int> double_talk;
};

Run run(selab::EchoCanceller& aec, const std::vector<float>& mic, const std::vector<float>& far) {
    const int b = aec.block();
    Run r{std::vector<float>(mic.size(), 0.0f), std::vector<float>(mic.size(), 0.0f), {}};
    std::vector<float> out(b);
    const int d = aec.delay_samples();
    for (size_t s = 0; s + b <= mic.size(); s += b) {
        aec.process(&mic[s], &far[s], out.data());
        std::copy(aec.linear_output(), aec.linear_output() + b, r.linear.begin() + s);
        for (int i = 0; i < b; ++i) {
            if (s + i >= size_t(d)) r.output[s + i - d] = out[i];
        }
        r.double_talk.push_back(aec.double_talk() ? 1 : 0);
    }
    return r;
}

// Echo return loss enhancement over [a, b): echo power over residual echo power, where
// the residual is the canceller output minus the near-end signal.
double erle(const std::vector<float>& echo, const std::vector<float>& out, const std::vector<float>& near,
            size_t a, size_t b) {
    double pe = 0.0, pr = 0.0;
    for (size_t i = a; i < b; ++i) {
        pe += double(echo[i]) * echo[i];
        const double r = double(out[i]) - (near.empty() ? 0.0 : near[i]);
        pr += r * r;
    }
    return db(pe / pr);
}

constexpr int kRate = 16000;

}  // namespace

TEST(EchoCanceller, NlmsConvergesOnSyntheticEchoPath) {
    selab::EchoParams p;
    p.post_filter = false;
    p.double_talk_detector = false;
    selab::EchoCanceller aec(p);
    const auto far = noise(kRate * 6, 0.1f, 1);
    const auto echo = convolve(far, echo_path(2));
    const auto r = run(aec, echo, far);
    // With step 0.5 and a 4096-tap filter, the echo reduction grows by roughly 7 dB per
    // second on white noise; it keeps growing and passes 30 dB within six seconds.
    double previous = 0.0;
    for (int second = 0; second < 6; ++second) {
        const double now = erle(echo, r.linear, {}, size_t(kRate) * second, size_t(kRate) * (second + 1));
        EXPECT_GT(now, previous + 3.0) << "second " << second;
        previous = now;
    }
    EXPECT_GT(previous, 30.0);
}

TEST(EchoCanceller, DoubleTalkDetectorProtectsTheFilter) {
    const auto far = noise(kRate * 10, 0.1f, 3);
    const auto echo = convolve(far, echo_path(4));
    // Near-end talker: a loud burst between 4 s and 6 s.
    std::vector<float> near(far.size(), 0.0f);
    const auto burst = noise(kRate * 2, 0.15f, 5);
    std::copy(burst.begin(), burst.end(), near.begin() + kRate * 4);
    std::vector<float> mic(far.size());
    for (size_t i = 0; i < mic.size(); ++i) mic[i] = echo[i] + near[i];

    double erle_after[2];
    for (int with_dtd = 0; with_dtd < 2; ++with_dtd) {
        selab::EchoParams p;
        p.post_filter = false;
        p.double_talk_detector = with_dtd == 1;
        selab::EchoCanceller aec(p);
        const auto r = run(aec, mic, far);
        // The 100 ms right after the burst show whether the filter was disturbed.
        erle_after[with_dtd] = erle(echo, r.linear, near, kRate * 6, kRate * 6 + kRate / 10);
        if (with_dtd) {
            int flagged = 0, total = 0;
            for (size_t blk = size_t(kRate * 4.2 / p.block); blk < size_t(kRate * 5.8 / p.block); ++blk) {
                flagged += r.double_talk[blk];
                ++total;
            }
            EXPECT_GT(flagged, total * 9 / 10) << "double talk not detected";
        }
    }
    EXPECT_GT(erle_after[1], 25.0);
    EXPECT_GT(erle_after[1], erle_after[0] + 10.0);
}

TEST(EchoCanceller, PostFilterReducesNonlinearResidualEcho) {
    const auto far = noise(kRate * 6, 0.2f, 6);
    std::vector<float> driven(far.size());
    for (size_t i = 0; i < far.size(); ++i) driven[i] = 0.5f * std::tanh(2.0f * far[i]);  // loudspeaker saturation
    const auto echo = convolve(driven, echo_path(7));
    double erle_db[2];
    for (int pf = 0; pf < 2; ++pf) {
        selab::EchoParams p;
        p.post_filter = pf == 1;
        selab::EchoCanceller aec(p);
        const auto r = run(aec, echo, far);
        erle_db[pf] = erle(echo, r.output, {}, kRate * 4, kRate * 6 - 2 * p.block);
    }
    EXPECT_GT(erle_db[1], erle_db[0] + 6.0);
}

TEST(EchoCanceller, RecoversAfterEchoPathChange) {
    // The echo path changes completely at 5 s (for example, the device is moved). The error
    // jumps about 30 dB, which the detector reads as double talk. With recovery at 2 dB/s
    // the detector releases the filter after roughly 12 s and it re-converges; without
    // recovery it stays frozen. Recovery from a full path change is slow by design.
    const auto far = noise(kRate * 26, 0.1f, 11);
    const auto echo_a = convolve(far, echo_path(12));
    const auto echo_b = convolve(far, echo_path(13));
    std::vector<float> mic(far.size());
    for (size_t i = 0; i < mic.size(); ++i) mic[i] = i < size_t(kRate) * 5 ? echo_a[i] : echo_b[i];
    double after[2];
    for (int recovery = 0; recovery < 2; ++recovery) {
        selab::EchoParams p;
        p.post_filter = false;
        p.dtd_recovery_db_per_s = recovery ? 2.0f : 0.0f;
        selab::EchoCanceller aec(p);
        const auto r = run(aec, mic, far);
        after[recovery] = erle(mic, r.linear, {}, kRate * 24, kRate * 26);
    }
    EXPECT_LT(after[0], 5.0);
    EXPECT_GT(after[1], 20.0);
}
