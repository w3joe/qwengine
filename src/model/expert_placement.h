#pragma once

#include "core/model_dims.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace qwengine::model {

// Whole-layer placement keeps expert IDs and kernel pointer strides identical on both tiers.
inline std::uint32_t gpu_expert_layer_count(std::uint32_t cpu_layers,
                                            std::uint64_t layer_bytes,
                                            std::uint64_t fixed_gpu_bytes,
                                            std::uint64_t weight_budget_bytes) {
    if (cpu_layers > dims::kLayers) {
        throw std::invalid_argument("cpu_expert_layers must be in [0,40]");
    }
    const auto requested = std::uint32_t(dims::kLayers) - cpu_layers;
    if (weight_budget_bytes == 0) return requested;
    if (fixed_gpu_bytes > weight_budget_bytes) {
        throw std::runtime_error(
            "GPU budget cannot hold dense/MTP weights; lower --ctx / --prefill-chunk or raise --vram-budget-mib");
    }
    const auto fitting = (weight_budget_bytes - fixed_gpu_bytes) / layer_bytes;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(requested, fitting));
}

} // namespace qwengine::model
