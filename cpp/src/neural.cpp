#include "selab/neural.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace selab {

namespace {

std::basic_string<ORTCHAR_T> to_ort_path(const std::string& path) {
    return std::basic_string<ORTCHAR_T>(path.begin(), path.end());
}

int metadata_int(Ort::ModelMetadata& meta, const char* key) {
    Ort::AllocatorWithDefaultOptions allocator;
    auto value = meta.LookupCustomMetadataMapAllocated(key, allocator);
    if (!value) throw std::runtime_error(std::string("model metadata is missing ") + key);
    return std::stoi(value.get());
}

}  // namespace

struct NeuralSuppressor::Runtime {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "selab"};
    Ort::SessionOptions options;
    Ort::Session session{nullptr};
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::IoBinding binding{nullptr};
    std::vector<Ort::Value> values;
    Ort::RunOptions run_options;
};

NeuralSuppressor::NeuralSuppressor(const std::string& model_path) : rt_(std::make_unique<Runtime>()) {
    if (model_path.empty()) throw std::invalid_argument("the neural method needs model=<path to .onnx>");
    rt_->options.SetIntraOpNumThreads(1);
    rt_->options.SetInterOpNumThreads(1);
    rt_->options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    rt_->options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    rt_->session = Ort::Session(rt_->env, to_ort_path(model_path).c_str(), rt_->options);

    Ort::ModelMetadata meta = rt_->session.GetModelMetadata();
    StftConfig cfg;
    cfg.sample_rate = metadata_int(meta, "sample_rate");
    cfg.window = metadata_int(meta, "window");
    cfg.hop = metadata_int(meta, "hop");
    cfg.nfft = metadata_int(meta, "nfft");
    const int layers = metadata_int(meta, "layers");
    const int hidden = metadata_int(meta, "hidden");
    stft_ = std::make_unique<Stft>(cfg);

    const int bins = stft_->bins();
    spectrum_.resize(bins);
    logpow_.assign(bins, 0.0f);
    mask_.assign(bins, 1.0f);
    state_.assign(static_cast<size_t>(layers) * hidden, 0.0f);
    state_out_.assign(state_.size(), 0.0f);

    const std::array<int64_t, 3> feat_shape{1, 1, bins};
    const std::array<int64_t, 3> state_shape{layers, 1, hidden};
    auto& v = rt_->values;
    v.push_back(Ort::Value::CreateTensor<float>(rt_->memory, logpow_.data(), logpow_.size(), feat_shape.data(), 3));
    v.push_back(Ort::Value::CreateTensor<float>(rt_->memory, state_.data(), state_.size(), state_shape.data(), 3));
    v.push_back(Ort::Value::CreateTensor<float>(rt_->memory, mask_.data(), mask_.size(), feat_shape.data(), 3));
    v.push_back(Ort::Value::CreateTensor<float>(rt_->memory, state_out_.data(), state_out_.size(), state_shape.data(), 3));
    rt_->binding = Ort::IoBinding(rt_->session);
    rt_->binding.BindInput("logpow", v[0]);
    rt_->binding.BindInput("state", v[1]);
    rt_->binding.BindOutput("mask", v[2]);
    rt_->binding.BindOutput("state_out", v[3]);
}

NeuralSuppressor::~NeuralSuppressor() = default;

void NeuralSuppressor::reset() {
    stft_->reset();
    std::fill(state_.begin(), state_.end(), 0.0f);
}

void NeuralSuppressor::process(const float* in, float* out) {
    const int bins = stft_->bins();
    stft_->analyze(in, spectrum_.data());
    for (int k = 0; k < bins; ++k) logpow_[k] = std::log(std::norm(spectrum_[k]) + 1e-10f);
    rt_->session.Run(rt_->run_options, rt_->binding);
    std::copy(state_out_.begin(), state_out_.end(), state_.begin());
    for (int k = 0; k < bins; ++k) spectrum_[k] *= mask_[k];
    stft_->synthesize(spectrum_.data(), out);
}

}  // namespace selab
