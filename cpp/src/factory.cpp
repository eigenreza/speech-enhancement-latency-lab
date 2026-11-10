#include "selab/factory.hpp"

#include <set>
#include <stdexcept>

#include "selab/classic.hpp"
#ifdef SELAB_WITH_ONNXRUNTIME
#include "selab/neural.hpp"
#endif
#ifdef SELAB_WITH_RNNOISE
#include "selab/rnnoise_processor.hpp"
#endif

namespace selab {

namespace {

class OptionReader {
public:
    explicit OptionReader(const Options& options) : options_(options) {}
    float number(const std::string& key, float fallback) {
        used_.insert(key);
        const auto it = options_.find(key);
        return it == options_.end() ? fallback : std::stof(it->second);
    }
    std::string text(const std::string& key, const std::string& fallback) {
        used_.insert(key);
        const auto it = options_.find(key);
        return it == options_.end() ? fallback : it->second;
    }
    void check_all_used() const {
        for (const auto& kv : options_) {
            if (!used_.count(kv.first)) throw std::invalid_argument("unknown option: " + kv.first);
        }
    }

private:
    const Options& options_;
    std::set<std::string> used_;
};

StftConfig read_stft(OptionReader& r) {
    StftConfig c;
    c.sample_rate = static_cast<int>(r.number("sample_rate", static_cast<float>(c.sample_rate)));
    c.window = static_cast<int>(r.number("window", static_cast<float>(c.window)));
    c.hop = static_cast<int>(r.number("hop", static_cast<float>(c.hop)));
    c.nfft = static_cast<int>(r.number("nfft", static_cast<float>(c.nfft)));
    return c;
}

}  // namespace

std::unique_ptr<FrameProcessor> make_processor(const std::string& method, const Options& options) {
    OptionReader r(options);
    std::unique_ptr<FrameProcessor> processor;
    if (method == "passthrough") {
        processor = std::make_unique<StftPassThrough>(read_stft(r));
    } else if (method == "specsub" || method == "wiener") {
        const StftConfig stft = read_stft(r);
        ClassicParams p;
        p.rule = method == "specsub" ? GainRule::kSpectralSubtraction : GainRule::kWiener;
        p.tracker.smoothing = r.number("smoothing", p.tracker.smoothing);
        p.tracker.window_seconds = r.number("window_seconds", p.tracker.window_seconds);
        p.tracker.subwindows = static_cast<int>(r.number("subwindows", static_cast<float>(p.tracker.subwindows)));
        p.tracker.bias = r.number("bias", p.tracker.bias);
        p.oversubtraction = r.number("oversubtraction", p.oversubtraction);
        p.dd_alpha = r.number("dd_alpha", p.dd_alpha);
        p.gain_floor = r.number("gain_floor", p.gain_floor);
        processor = std::make_unique<ClassicSuppressor>(stft, p);
#ifdef SELAB_WITH_ONNXRUNTIME
    } else if (method == "neural") {
        processor = std::make_unique<NeuralSuppressor>(r.text("model", ""));
#endif
#ifdef SELAB_WITH_RNNOISE
    } else if (method == "rnnoise") {
        processor = std::make_unique<RnnoiseProcessor>();
#endif
    } else {
        throw std::invalid_argument("unknown method: " + method);
    }
    r.check_all_used();
    return processor;
}

}  // namespace selab
