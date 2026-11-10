#include "selab/echo.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace selab {

namespace {

float block_power(const float* x, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += double(x[i]) * x[i];
    return static_cast<float>(s / n);
}

StftConfig pf_config(const EchoParams& p) { return {p.sample_rate, 2 * p.block, p.block, 2 * p.block}; }

}  // namespace

EchoCanceller::EchoCanceller(const EchoParams& params)
    : p_(params),
      n_(2 * params.block),
      bins_(params.block + 1),
      fft_(2 * params.block),
      far_buf_(2 * params.block, 0.0f),
      far_spec_(static_cast<size_t>(params.partitions) * (params.block + 1)),
      weights_(static_cast<size_t>(params.partitions) * (params.block + 1)),
      far_power_(params.block + 1, 0.0f),
      spec_(params.block + 1),
      err_spec_(params.block + 1),
      time_(2 * params.block, 0.0f),
      echo_(params.block, 0.0f),
      error_(params.block, 0.0f),
      pf_error_(pf_config(params)),
      pf_echo_(pf_config(params)),
      pf_e_(params.block + 1),
      pf_y_(params.block + 1),
      pf_e_pow_(params.block + 1, 0.0f),
      pf_y_pow_(params.block + 1, 0.0f) {
    if (p_.partitions < 1 || p_.step <= 0.0f || p_.step > 1.0f) throw std::invalid_argument("bad echo parameters");
    reset();
}

void EchoCanceller::reset() {
    std::fill(far_buf_.begin(), far_buf_.end(), 0.0f);
    std::fill(far_spec_.begin(), far_spec_.end(), std::complex<float>{});
    std::fill(weights_.begin(), weights_.end(), std::complex<float>{});
    std::fill(far_power_.begin(), far_power_.end(), 0.0f);
    head_ = 0;
    err_level_ = 0.0f;
    echo_level_ = 0.0f;
    mic_level_ = 0.0f;
    floor_db_ = 0.0f;
    floor_set_ = false;
    hold_ = 0;
    pf_error_.reset();
    pf_echo_.reset();
    std::fill(pf_e_pow_.begin(), pf_e_pow_.end(), 0.0f);
    std::fill(pf_y_pow_.begin(), pf_y_pow_.end(), 0.0f);
    pf_ey_ = 0.0;
    pf_yy_ = 0.0;
    leakage_ = 0.5f;
}

void EchoCanceller::update_double_talk(bool far_active) {
    if (hold_ > 0) --hold_;
    if (!p_.double_talk_detector || !far_active) return;
    // Until the filter produces a meaningful echo estimate there is nothing to compare
    // against; the filter adapts freely in that phase.
    if (echo_level_ < 1e-3f * mic_level_) return;
    const float ratio_db = 10.0f * std::log10((err_level_ + 1e-20f) / (echo_level_ + 1e-20f));
    // The typical ratio starts at the first measurement and follows the filter down as it
    // converges; starting from a fixed value would block adaptation from the beginning.
    if (!floor_set_) {
        floor_db_ = ratio_db;
        floor_set_ = true;
    }
    if (ratio_db > floor_db_ + p_.dtd_margin_db) {
        hold_ = p_.dtd_hold_blocks;
        floor_db_ += p_.dtd_recovery_db_per_s * float(p_.block) / p_.sample_rate;
    } else if (hold_ == 0) {
        floor_db_ += p_.dtd_floor_smoothing * (ratio_db - floor_db_);
    }
}

void EchoCanceller::process(const float* mic, const float* far, float* out) {
    const int b = p_.block;
    const int parts = p_.partitions;

    // Newest far-end partition spectrum from the last two blocks (overlap-save).
    std::copy(far_buf_.begin() + b, far_buf_.end(), far_buf_.begin());
    std::copy(far, far + b, far_buf_.begin() + b);
    head_ = (head_ + parts - 1) % parts;
    std::complex<float>* newest = &far_spec_[static_cast<size_t>(head_) * bins_];
    fft_.forward(far_buf_.data(), newest);

    // Echo estimate: sum over partitions of filter times delayed far-end spectra.
    std::fill(spec_.begin(), spec_.end(), std::complex<float>{});
    for (int q = 0; q < parts; ++q) {
        const std::complex<float>* x = &far_spec_[static_cast<size_t>((head_ + q) % parts) * bins_];
        const std::complex<float>* w = &weights_[static_cast<size_t>(q) * bins_];
        for (int k = 0; k < bins_; ++k) spec_[k] += w[k] * x[k];
    }
    fft_.inverse(spec_.data(), time_.data());
    for (int i = 0; i < b; ++i) {
        echo_[i] = time_[b + i];
        error_[i] = mic[i] - echo_[i];
    }

    // Far-end activity and double talk decide whether the filter adapts.
    const float far_block = block_power(far, b);
    const bool far_active = 10.0f * std::log10(far_block + 1e-20f) > p_.far_active_db;
    err_level_ = 0.5f * err_level_ + 0.5f * block_power(error_.data(), b);
    echo_level_ = 0.5f * echo_level_ + 0.5f * block_power(echo_.data(), b);
    mic_level_ = 0.5f * mic_level_ + 0.5f * block_power(mic, b);
    update_double_talk(far_active);
    adapted_ = far_active && !double_talk();

    for (int k = 0; k < bins_; ++k) {
        far_power_[k] = p_.far_smoothing * far_power_[k] + (1.0f - p_.far_smoothing) * std::norm(newest[k]);
    }

    if (adapted_) {
        std::fill(time_.begin(), time_.begin() + b, 0.0f);
        std::copy(error_.begin(), error_.end(), time_.begin() + b);
        fft_.forward(time_.data(), err_spec_.data());
        // Regularization: the expected |X|^2 of far-end audio at the activity threshold.
        const float floor_power = float(n_) * std::pow(10.0f, p_.far_active_db / 10.0f);
        for (int k = 0; k < bins_; ++k) {
            err_spec_[k] *= p_.step / (parts * far_power_[k] + floor_power);
        }
        for (int q = 0; q < parts; ++q) {
            const std::complex<float>* x = &far_spec_[static_cast<size_t>((head_ + q) % parts) * bins_];
            std::complex<float>* w = &weights_[static_cast<size_t>(q) * bins_];
            for (int k = 0; k < bins_; ++k) spec_[k] = std::conj(x[k]) * err_spec_[k];
            // Gradient constraint: keep only the first block of the impulse response, so
            // each partition stays a linear (not circular) convolution.
            fft_.inverse(spec_.data(), time_.data());
            std::fill(time_.begin() + b, time_.end(), 0.0f);
            fft_.forward(time_.data(), spec_.data());
            for (int k = 0; k < bins_; ++k) w[k] += spec_[k];
        }
    }

    if (p_.post_filter) {
        post_filter(out);
    } else {
        std::copy(error_.begin(), error_.end(), out);
    }
}

void EchoCanceller::post_filter(float* out) {
    pf_error_.analyze(error_.data(), pf_e_.data());
    pf_echo_.analyze(echo_.data(), pf_y_.data());
    const float a = 0.7f;
    double ey = 0.0, yy = 0.0;
    for (int k = 0; k < bins_; ++k) {
        const float pe = std::norm(pf_e_[k]);
        const float py = std::norm(pf_y_[k]);
        pf_e_pow_[k] = a * pf_e_pow_[k] + (1.0f - a) * pe;
        pf_y_pow_[k] = a * pf_y_pow_[k] + (1.0f - a) * py;
        ey += double(pe) * py;
        yy += double(py) * py;
    }
    // Leakage: how much of the predicted echo power is still left in the error. Learned
    // only while the filter adapts (far end active, no double talk).
    if (adapted_) {
        pf_ey_ = 0.95 * pf_ey_ + 0.05 * ey;
        pf_yy_ = 0.95 * pf_yy_ + 0.05 * yy;
        if (pf_yy_ > 0.0) leakage_ = static_cast<float>(std::clamp(pf_ey_ / pf_yy_, 0.005, 1.0));
    }
    const float floor2 = p_.pf_gain_floor * p_.pf_gain_floor;
    for (int k = 0; k < bins_; ++k) {
        const float residual = p_.pf_overestimate * leakage_ * pf_y_pow_[k];
        const float g2 = 1.0f - residual / (pf_e_pow_[k] + 1e-12f);
        pf_e_[k] *= std::sqrt(std::max(g2, floor2));
    }
    pf_error_.synthesize(pf_e_.data(), out);
}

}  // namespace selab
