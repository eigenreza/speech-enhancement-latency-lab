// Python bindings: experiments call the same C++ processors that the benchmark measures.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <memory>
#include <sstream>
#include <string>

#include "selab/echo.hpp"
#include "selab/factory.hpp"

namespace py = pybind11;

namespace {

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

selab::Options to_options(const py::dict& kwargs) {
    selab::Options options;
    for (const auto& item : kwargs) {
        const std::string key = py::str(item.first);
        const py::handle value = item.second;
        if (py::isinstance<py::bool_>(value)) {
            options[key] = value.cast<bool>() ? "1" : "0";
        } else if (py::isinstance<py::float_>(value)) {
            std::ostringstream text;
            text.precision(9);
            text << value.cast<double>();
            options[key] = text.str();
        } else {
            options[key] = py::str(value);
        }
    }
    return options;
}

class PyProcessor {
public:
    PyProcessor(const std::string& method, const py::kwargs& kwargs)
        : method_(method), impl_(selab::make_processor(method, to_options(kwargs))) {}

    int sample_rate() const { return impl_->sample_rate(); }
    int hop() const { return impl_->hop(); }
    int delay_samples() const { return impl_->delay_samples(); }
    int latency_samples() const { return impl_->latency_samples(); }
    void reset() { impl_->reset(); }

    FloatArray process_block(const FloatArray& block) {
        if (block.ndim() != 1 || block.shape(0) != impl_->hop()) {
            throw std::invalid_argument("block must be a 1-D array of hop samples");
        }
        FloatArray out(impl_->hop());
        impl_->process(block.data(), out.mutable_data());
        return out;
    }

    // Streams a whole signal through the processor, hop by hop. With align=True the
    // processing delay is removed and the output has the same length as the input.
    FloatArray process(const FloatArray& signal, bool align) {
        if (signal.ndim() != 1) throw std::invalid_argument("signal must be 1-D");
        const size_t n = static_cast<size_t>(signal.shape(0));
        const size_t hop = static_cast<size_t>(impl_->hop());
        const size_t delay = align ? static_cast<size_t>(impl_->delay_samples()) : 0;
        const size_t blocks = (n + delay + hop - 1) / hop;
        std::vector<float> in(blocks * hop, 0.0f), out(blocks * hop, 0.0f);
        std::memcpy(in.data(), signal.data(), n * sizeof(float));
        {
            py::gil_scoped_release release;
            for (size_t b = 0; b < blocks; ++b) impl_->process(&in[b * hop], &out[b * hop]);
        }
        FloatArray result(static_cast<py::ssize_t>(n));
        std::memcpy(result.mutable_data(), out.data() + delay, n * sizeof(float));
        return result;
    }

    std::string repr() const {
        return "Processor('" + method_ + "', sample_rate=" + std::to_string(sample_rate()) +
               ", hop=" + std::to_string(hop()) + ")";
    }

private:
    std::string method_;
    std::unique_ptr<selab::FrameProcessor> impl_;
};

selab::EchoParams echo_params(const py::kwargs& kwargs) {
    selab::EchoParams p;
    for (const auto& item : kwargs) {
        const std::string key = py::str(item.first);
        const py::handle v = item.second;
        if (key == "sample_rate") p.sample_rate = v.cast<int>();
        else if (key == "block") p.block = v.cast<int>();
        else if (key == "partitions") p.partitions = v.cast<int>();
        else if (key == "step") p.step = v.cast<float>();
        else if (key == "far_smoothing") p.far_smoothing = v.cast<float>();
        else if (key == "far_active_db") p.far_active_db = v.cast<float>();
        else if (key == "double_talk_detector") p.double_talk_detector = v.cast<bool>();
        else if (key == "dtd_margin_db") p.dtd_margin_db = v.cast<float>();
        else if (key == "dtd_floor_smoothing") p.dtd_floor_smoothing = v.cast<float>();
        else if (key == "dtd_hold_blocks") p.dtd_hold_blocks = v.cast<int>();
        else if (key == "dtd_recovery_db_per_s") p.dtd_recovery_db_per_s = v.cast<float>();
        else if (key == "post_filter") p.post_filter = v.cast<bool>();
        else if (key == "pf_overestimate") p.pf_overestimate = v.cast<float>();
        else if (key == "pf_gain_floor") p.pf_gain_floor = v.cast<float>();
        else throw std::invalid_argument("unknown echo option: " + key);
    }
    return p;
}

// Runs the echo canceller over whole signals, block by block. Returns the output aligned
// to the mic signal, the linear-stage output, and per-sample double-talk and adaptation flags.
py::dict run_echo_canceller(const FloatArray& mic, const FloatArray& far, const py::kwargs& kwargs) {
    if (mic.ndim() != 1 || far.ndim() != 1 || mic.shape(0) != far.shape(0)) {
        throw std::invalid_argument("mic and far must be 1-D arrays of the same length");
    }
    selab::EchoCanceller aec(echo_params(kwargs));
    const size_t n = static_cast<size_t>(mic.shape(0));
    const size_t b = static_cast<size_t>(aec.block());
    const size_t d = static_cast<size_t>(aec.delay_samples());
    const size_t blocks = (n + d + b - 1) / b;
    std::vector<float> m(blocks * b, 0.0f), f(blocks * b, 0.0f), out(blocks * b), lin(blocks * b);
    std::vector<uint8_t> dt(blocks * b), adapt(blocks * b);
    std::memcpy(m.data(), mic.data(), n * sizeof(float));
    std::memcpy(f.data(), far.data(), n * sizeof(float));
    {
        py::gil_scoped_release release;
        for (size_t k = 0; k < blocks; ++k) {
            aec.process(&m[k * b], &f[k * b], &out[k * b]);
            std::memcpy(&lin[k * b], aec.linear_output(), b * sizeof(float));
            std::fill(dt.begin() + k * b, dt.begin() + (k + 1) * b, aec.double_talk() ? 1 : 0);
            std::fill(adapt.begin() + k * b, adapt.begin() + (k + 1) * b, aec.adapted() ? 1 : 0);
        }
    }
    auto slice = [n](const std::vector<float>& v, size_t offset) {
        FloatArray a(static_cast<py::ssize_t>(n));
        std::memcpy(a.mutable_data(), v.data() + offset, n * sizeof(float));
        return a;
    };
    auto flags = [n](const std::vector<uint8_t>& v) {
        py::array_t<bool> a(static_cast<py::ssize_t>(n));
        for (size_t i = 0; i < n; ++i) a.mutable_data()[i] = v[i] != 0;
        return a;
    };
    py::dict result;
    result["output"] = slice(out, d);
    result["linear"] = slice(lin, 0);
    result["double_talk"] = flags(dt);
    result["adapted"] = flags(adapt);
    result["delay_samples"] = aec.delay_samples();
    result["latency_samples"] = aec.latency_samples();
    return result;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "Streaming speech enhancement processors implemented in C++.";
    py::class_<PyProcessor>(m, "Processor")
        .def(py::init<const std::string&, const py::kwargs&>(), py::arg("method"))
        .def_property_readonly("sample_rate", &PyProcessor::sample_rate)
        .def_property_readonly("hop", &PyProcessor::hop)
        .def_property_readonly("delay_samples", &PyProcessor::delay_samples)
        .def_property_readonly("latency_samples", &PyProcessor::latency_samples)
        .def("reset", &PyProcessor::reset)
        .def("process_block", &PyProcessor::process_block, py::arg("block"))
        .def("process", &PyProcessor::process, py::arg("signal"), py::arg("align") = true)
        .def("__repr__", &PyProcessor::repr);
    m.def("run_echo_canceller", &run_echo_canceller, py::arg("mic"), py::arg("far"),
          "Run the echo canceller over whole signals. Keyword arguments set EchoParams fields.");
#ifdef SELAB_WITH_ONNXRUNTIME
    m.attr("has_onnxruntime") = true;
#else
    m.attr("has_onnxruntime") = false;
#endif
}
