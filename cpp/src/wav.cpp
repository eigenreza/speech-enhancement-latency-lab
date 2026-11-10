#include "selab/wav.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace selab {

namespace {

uint32_t u32(const unsigned char* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (uint32_t(p[3]) << 24); }
uint16_t u16(const unsigned char* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }

void put32(std::ofstream& f, uint32_t v) {
    const unsigned char b[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
    f.write(reinterpret_cast<const char*>(b), 4);
}
void put16(std::ofstream& f, uint16_t v) {
    const unsigned char b[2] = {uint8_t(v), uint8_t(v >> 8)};
    f.write(reinterpret_cast<const char*>(b), 2);
}

}  // namespace

Audio read_wav(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<unsigned char> data((std::istreambuf_iterator<char>(f)), {});
    if (data.size() < 12 || std::memcmp(data.data(), "RIFF", 4) || std::memcmp(data.data() + 8, "WAVE", 4)) {
        throw std::runtime_error("not a WAV file: " + path);
    }
    int format = 0, channels = 0, bits = 0;
    Audio audio;
    size_t pos = 12;
    while (pos + 8 <= data.size()) {
        const unsigned char* chunk = data.data() + pos;
        const uint32_t size = u32(chunk + 4);
        const unsigned char* body = chunk + 8;
        if (pos + 8 + size > data.size()) throw std::runtime_error("truncated WAV: " + path);
        if (!std::memcmp(chunk, "fmt ", 4)) {
            format = u16(body);
            channels = u16(body + 2);
            audio.sample_rate = static_cast<int>(u32(body + 4));
            bits = u16(body + 14);
            if (format == 0xFFFE && size >= 26) format = u16(body + 24);
        } else if (!std::memcmp(chunk, "data", 4)) {
            if (channels <= 0) throw std::runtime_error("data before fmt in " + path);
            const int bytes = bits / 8;
            const size_t frames = size / (static_cast<size_t>(bytes) * channels);
            audio.samples.resize(frames);
            for (size_t i = 0; i < frames; ++i) {
                const unsigned char* s = body + i * bytes * channels;
                if (format == 1 && bits == 16) {
                    audio.samples[i] = static_cast<int16_t>(u16(s)) / 32768.0f;
                } else if (format == 3 && bits == 32) {
                    float v;
                    std::memcpy(&v, s, 4);
                    audio.samples[i] = v;
                } else {
                    throw std::runtime_error("unsupported WAV sample format in " + path);
                }
            }
            return audio;
        }
        pos += 8 + size + (size & 1);
    }
    throw std::runtime_error("no data chunk in " + path);
}

void write_wav(const std::string& path, const Audio& audio) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    const uint32_t bytes = static_cast<uint32_t>(audio.samples.size() * 2);
    f.write("RIFF", 4);
    put32(f, 36 + bytes);
    f.write("WAVEfmt ", 8);
    put32(f, 16);
    put16(f, 1);
    put16(f, 1);
    put32(f, static_cast<uint32_t>(audio.sample_rate));
    put32(f, static_cast<uint32_t>(audio.sample_rate * 2));
    put16(f, 2);
    put16(f, 16);
    f.write("data", 4);
    put32(f, bytes);
    for (float v : audio.samples) {
        const float c = std::clamp(v, -1.0f, 32767.0f / 32768.0f);
        put16(f, static_cast<uint16_t>(static_cast<int16_t>(std::lround(c * 32768.0f))));
    }
}

}  // namespace selab
