// Fails if a processing call allocates memory. Global operator new is replaced with a
// counting version, and counting is switched on only around the process() calls.
#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <new>
#include <random>
#include <string>
#include <vector>

#include "selab/echo.hpp"
#include "selab/factory.hpp"

namespace {
std::atomic<long> g_allocations{0};
thread_local bool g_counting = false;
}  // namespace

void* operator new(std::size_t size) {
    if (g_counting) ++g_allocations;
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

long allocations_during_processing(const std::string& method, const selab::Options& options) {
    auto processor = selab::make_processor(method, options);
    const int hop = processor->hop();
    std::mt19937 rng(1);
    std::normal_distribution<float> g(0.0f, 0.1f);
    std::vector<float> in(hop), out(hop);
    g_allocations = 0;
    for (int f = 0; f < 2000; ++f) {
        for (float& v : in) v = g(rng);
        g_counting = true;
        processor->process(in.data(), out.data());
        g_counting = false;
    }
    return g_allocations.load();
}

}  // namespace

TEST(NoAllocation, CounterDetectsAllocations) {
    g_allocations = 0;
    g_counting = true;
    auto* v = new std::vector<float>(100);
    g_counting = false;
    delete v;
    EXPECT_GE(g_allocations.load(), 1);
}

TEST(NoAllocation, ClassicChainsDoNotAllocate) {
    for (const char* method : {"passthrough", "specsub", "wiener"}) {
        EXPECT_EQ(allocations_during_processing(method, {}), 0) << method;
    }
}

TEST(NoAllocation, EchoCancellerDoesNotAllocate) {
    selab::EchoCanceller aec(selab::EchoParams{});
    const int b = aec.block();
    std::mt19937 rng(2);
    std::normal_distribution<float> g(0.0f, 0.1f);
    std::vector<float> mic(b), far(b), out(b);
    g_allocations = 0;
    for (int f = 0; f < 1000; ++f) {
        for (int i = 0; i < b; ++i) {
            far[i] = g(rng);
            mic[i] = 0.5f * far[i] + 0.1f * g(rng);
        }
        g_counting = true;
        aec.process(mic.data(), far.data(), out.data());
        g_counting = false;
    }
    EXPECT_EQ(g_allocations.load(), 0);
}
