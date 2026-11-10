// Real-time-factor benchmark. Runs one method on white noise, one hop at a time, on a
// single pinned core, and prints per-frame timing statistics as one JSON object.
// Real-time factor = mean processing time per frame / duration of one hop of audio.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "selab/echo.hpp"
#include "selab/factory.hpp"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#else
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#endif

namespace {

void pin_to_core(int core) {
#ifdef _WIN32
    SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << core);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
}

double peak_memory_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
    return pmc.PeakWorkingSetSize / 1e6;
#else
    rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss / 1e3;
#endif
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: selab_bench METHOD [frames=N] [core=N] [key=value ...]\n");
        return 2;
    }
    try {
        int frames = 20000, core = 0;
        selab::Options options;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            const auto eq = arg.find('=');
            if (eq == std::string::npos) throw std::invalid_argument("expected key=value: " + arg);
            const std::string key = arg.substr(0, eq), value = arg.substr(eq + 1);
            if (key == "frames") frames = std::stoi(value);
            else if (key == "core") core = std::stoi(value);
            else options[key] = value;
        }
        pin_to_core(core);
        const std::string method = argv[1];
        // The echo canceller takes a second input (the far-end signal), so it has its own
        // loop. "aec" includes the post-filter, "aec_linear" is the adaptive filter alone.
        const bool echo = method == "aec" || method == "aec_linear";
        std::unique_ptr<selab::FrameProcessor> processor;
        std::unique_ptr<selab::EchoCanceller> aec;
        int hop = 0, rate = 0, latency = 0;
        if (echo) {
            selab::EchoParams p;
            p.post_filter = method == "aec";
            aec = std::make_unique<selab::EchoCanceller>(p);
            hop = aec->block();
            rate = p.sample_rate;
            latency = aec->latency_samples();
        } else {
            processor = selab::make_processor(method, options);
            hop = processor->hop();
            rate = processor->sample_rate();
            latency = processor->latency_samples();
        }
        std::mt19937 rng(1234);
        std::normal_distribution<float> noise(0.0f, 0.03f);
        std::vector<float> in(static_cast<size_t>(hop) * 256), far_end(in.size()), out(hop);
        for (float& v : in) v = noise(rng);
        for (float& v : far_end) v = noise(rng);

        using clock = std::chrono::steady_clock;
        const int warmup = 500;
        std::vector<double> times(frames);
        for (int f = 0; f < warmup + frames; ++f) {
            const size_t offset = static_cast<size_t>(f % 256) * hop;
            const auto t0 = clock::now();
            if (echo) aec->process(&in[offset], &far_end[offset], out.data());
            else processor->process(&in[offset], out.data());
            const auto t1 = clock::now();
            if (f >= warmup) times[f - warmup] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        double sum = 0.0;
        for (double t : times) sum += t;
        std::sort(times.begin(), times.end());
        const double mean = sum / frames;
        const double hop_us = 1e6 * hop / rate;
        std::printf(
            "{\"method\": \"%s\", \"sample_rate\": %d, \"hop\": %d, \"frames\": %d, "
            "\"latency_ms\": %.3f, \"mean_us\": %.3f, \"median_us\": %.3f, \"p99_us\": %.3f, "
            "\"max_us\": %.3f, \"rtf\": %.6f, \"peak_memory_mb\": %.2f}\n",
            argv[1], rate, hop, frames, 1000.0 * latency / rate, mean,
            times[frames / 2], times[static_cast<size_t>(frames * 0.99)], times.back(), mean / hop_us,
            peak_memory_mb());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
