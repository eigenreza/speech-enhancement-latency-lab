#pragma once

#include <complex>
#include <memory>
#include <string>
#include <vector>

#include "selab/processor.hpp"
#include "selab/stft.hpp"

namespace selab {

// Runs the small mask-estimation network frame by frame with ONNX Runtime.
// The ONNX file holds one network step: (log power, GRU state) -> (mask, new GRU state),
// and its metadata gives the STFT layout. All tensors are created over buffers allocated
// in the constructor and bound once, so process() does no allocation of its own and
// copies no tensors. ONNX Runtime runs on one thread with its own memory arena.
class NeuralSuppressor : public FrameProcessor {
public:
    explicit NeuralSuppressor(const std::string& model_path);
    ~NeuralSuppressor() override;

    int sample_rate() const override { return stft_->config().sample_rate; }
    int hop() const override { return stft_->config().hop; }
    int delay_samples() const override { return stft_->delay_samples(); }
    int latency_samples() const override { return stft_->latency_samples(); }
    void process(const float* in, float* out) override;
    void reset() override;

private:
    struct Runtime;
    std::unique_ptr<Runtime> rt_;
    std::unique_ptr<Stft> stft_;
    std::vector<std::complex<float>> spectrum_;
    std::vector<float> logpow_;
    std::vector<float> mask_;
    std::vector<float> state_;
    std::vector<float> state_out_;
};

}  // namespace selab
