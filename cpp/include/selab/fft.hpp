#pragma once

#include <complex>
#include <vector>

namespace selab {

// Radix-2 FFT for real signals. All tables and scratch buffers are allocated in the
// constructor, so forward() and inverse() never allocate.
class RealFft {
public:
    explicit RealFft(int size);

    int size() const { return n_; }
    int bins() const { return n_ / 2 + 1; }

    // in: size() real samples. out: bins() complex values.
    void forward(const float* in, std::complex<float>* out);
    // in: bins() complex values of a Hermitian spectrum. out: size() real samples.
    // Scaled by 1/size(), so inverse(forward(x)) == x.
    void inverse(const std::complex<float>* in, float* out);

private:
    void transform(bool inverse);

    int n_;
    std::vector<int> bitrev_;
    std::vector<std::complex<float>> twiddle_;
    std::vector<std::complex<float>> work_;
};

}  // namespace selab
