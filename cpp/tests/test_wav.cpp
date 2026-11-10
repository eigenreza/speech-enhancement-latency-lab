#include <gtest/gtest.h>

#include <cstdio>
#include <string>

#include "selab/wav.hpp"

TEST(Wav, RoundTripsPcm16) {
    selab::Audio a;
    a.sample_rate = 16000;
    for (int i = 0; i < 1000; ++i) a.samples.push_back((i % 200 - 100) / 128.0f);
    const std::string path = ::testing::TempDir() + "selab_roundtrip.wav";
    selab::write_wav(path, a);
    const selab::Audio b = selab::read_wav(path);
    std::remove(path.c_str());
    ASSERT_EQ(b.sample_rate, 16000);
    ASSERT_EQ(b.samples.size(), a.samples.size());
    for (size_t i = 0; i < a.samples.size(); ++i) EXPECT_NEAR(b.samples[i], a.samples[i], 1.0f / 32768.0f);
}
