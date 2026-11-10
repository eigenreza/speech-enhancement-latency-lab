#pragma once

#include <string>
#include <vector>

namespace selab {

struct Audio {
    int sample_rate = 0;
    std::vector<float> samples;  // mono, first channel of the file
};

// Reads 16-bit PCM or 32-bit float WAV files. Throws std::runtime_error on failure.
Audio read_wav(const std::string& path);
// Writes 16-bit PCM mono with only the fmt and data chunks (no metadata).
void write_wav(const std::string& path, const Audio& audio);

}  // namespace selab
