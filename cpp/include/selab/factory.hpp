#pragma once

#include <map>
#include <memory>
#include <string>

#include "selab/processor.hpp"

namespace selab {

using Options = std::map<std::string, std::string>;

// Builds a processor by name: "passthrough", "specsub", "wiener", plus "neural" when the
// library is built with ONNX Runtime and "rnnoise" when built with RNNoise. Options are
// key=value settings, for example "oversubtraction" -> "2.0" or "model" -> "model.onnx".
// Unknown keys throw.
std::unique_ptr<FrameProcessor> make_processor(const std::string& method, const Options& options);

}  // namespace selab
