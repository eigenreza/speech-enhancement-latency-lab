#include "selab/stft.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace selab {

Stft::Stft(const StftConfig& config)
    : cfg_(config),
      fft_(config.nfft),
      window_(config.window),
      input_(config.window, 0.0f),
      frame_(config.nfft, 0.0f),
      output_(config.window, 0.0f) {
    if (cfg_.hop <= 0 || cfg_.window != 2 * cfg_.hop || cfg_.nfft < cfg_.window) {
        throw std::invalid_argument("STFT needs window == 2 * hop and nfft >= window");
    }
    const double pi = 3.14159265358979323846;
    for (int i = 0; i < cfg_.window; ++i) {
        const double hann = 0.5 - 0.5 * std::cos(2.0 * pi * i / cfg_.window);
        window_[i] = static_cast<float>(std::sqrt(hann));
    }
}

void Stft::reset() {
    std::fill(input_.begin(), input_.end(), 0.0f);
    std::fill(output_.begin(), output_.end(), 0.0f);
}

void Stft::analyze(const float* in, std::complex<float>* spectrum) {
    const int keep = cfg_.window - cfg_.hop;
    std::copy(input_.begin() + cfg_.hop, input_.end(), input_.begin());
    std::copy(in, in + cfg_.hop, input_.begin() + keep);
    for (int i = 0; i < cfg_.window; ++i) frame_[i] = input_[i] * window_[i];
    std::fill(frame_.begin() + cfg_.window, frame_.end(), 0.0f);
    fft_.forward(frame_.data(), spectrum);
}

void Stft::synthesize(const std::complex<float>* spectrum, float* out) {
    fft_.inverse(spectrum, frame_.data());
    for (int i = 0; i < cfg_.window; ++i) output_[i] += frame_[i] * window_[i];
    std::copy(output_.begin(), output_.begin() + cfg_.hop, out);
    std::copy(output_.begin() + cfg_.hop, output_.end(), output_.begin());
    std::fill(output_.end() - cfg_.hop, output_.end(), 0.0f);
}

}  // namespace selab
