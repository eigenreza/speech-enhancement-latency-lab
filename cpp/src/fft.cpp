#include "selab/fft.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace selab {

RealFft::RealFft(int size) : n_(size), bitrev_(size), twiddle_(size / 2), work_(size) {
    if (size < 2 || (size & (size - 1)) != 0) {
        throw std::invalid_argument("FFT size must be a power of two");
    }
    int bits = 0;
    while ((1 << bits) < n_) ++bits;
    for (int i = 0; i < n_; ++i) {
        int r = 0;
        for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1) << (bits - 1 - b);
        bitrev_[i] = r;
    }
    const double pi = 3.14159265358979323846;
    for (int k = 0; k < n_ / 2; ++k) {
        const double a = -2.0 * pi * k / n_;
        twiddle_[k] = {static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))};
    }
}

void RealFft::transform(bool inverse) {
    for (int i = 0; i < n_; ++i) {
        if (i < bitrev_[i]) std::swap(work_[i], work_[bitrev_[i]]);
    }
    for (int len = 2; len <= n_; len <<= 1) {
        const int half = len / 2;
        const int step = n_ / len;
        for (int start = 0; start < n_; start += len) {
            for (int j = 0; j < half; ++j) {
                std::complex<float> w = twiddle_[j * step];
                if (inverse) w = std::conj(w);
                const std::complex<float> u = work_[start + j];
                const std::complex<float> v = work_[start + j + half] * w;
                work_[start + j] = u + v;
                work_[start + j + half] = u - v;
            }
        }
    }
}

void RealFft::forward(const float* in, std::complex<float>* out) {
    for (int i = 0; i < n_; ++i) work_[i] = {in[i], 0.0f};
    transform(false);
    for (int k = 0; k < bins(); ++k) out[k] = work_[k];
}

void RealFft::inverse(const std::complex<float>* in, float* out) {
    const int nb = bins();
    for (int k = 0; k < nb; ++k) work_[k] = in[k];
    for (int k = nb; k < n_; ++k) work_[k] = std::conj(in[n_ - k]);
    transform(true);
    const float scale = 1.0f / static_cast<float>(n_);
    for (int i = 0; i < n_; ++i) out[i] = work_[i].real() * scale;
}

}  // namespace selab
