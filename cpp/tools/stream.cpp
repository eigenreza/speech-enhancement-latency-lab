// Processes a WAV file frame by frame through one method, as a device would: the input
// is fed hop samples at a time and the output stream is written as it is produced.
// With --align, the method's delay is removed so output lines up with the input.
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "selab/factory.hpp"
#include "selab/wav.hpp"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: selab_stream METHOD IN.wav OUT.wav [--align] [key=value ...]\n");
        return 2;
    }
    try {
        bool align = false;
        selab::Options options;
        for (int i = 4; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--align") {
                align = true;
                continue;
            }
            const auto eq = arg.find('=');
            if (eq == std::string::npos) throw std::invalid_argument("expected key=value: " + arg);
            options[arg.substr(0, eq)] = arg.substr(eq + 1);
        }
        const selab::Audio input = selab::read_wav(argv[2]);
        const std::string method = argv[1];
        const bool stft_method = method == "passthrough" || method == "specsub" || method == "wiener";
        if (stft_method && !options.count("sample_rate")) {
            options["sample_rate"] = std::to_string(input.sample_rate);
        }
        auto processor = selab::make_processor(argv[1], options);
        if (processor->sample_rate() != input.sample_rate) {
            throw std::runtime_error("input sample rate does not match the method");
        }
        const int hop = processor->hop();
        const int delay = align ? processor->delay_samples() : 0;
        const size_t n = input.samples.size();
        const size_t blocks = (n + delay + hop - 1) / hop;
        std::vector<float> in(blocks * hop, 0.0f), out(blocks * hop, 0.0f);
        std::memcpy(in.data(), input.samples.data(), n * sizeof(float));
        for (size_t b = 0; b < blocks; ++b) processor->process(&in[b * hop], &out[b * hop]);
        selab::Audio output;
        output.sample_rate = input.sample_rate;
        output.samples.assign(out.begin() + delay, out.begin() + delay + n);
        selab::write_wav(argv[3], output);
        std::printf("%s: %zu samples, hop %d, delay %d samples, latency %.1f ms\n", argv[1], n, hop,
                    processor->delay_samples(), 1000.0 * processor->latency_samples() / processor->sample_rate());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
