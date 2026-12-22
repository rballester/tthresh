// Coding of the Tucker core (by bit planes) and the factor matrices (by prediction).
//
// Core magnitudes are divided by a real-valued step, chosen to meet the error
// target exactly, and rounded to integers with a dead zone around zero. These
// are coded plane by plane, from the most significant down. Within a plane:
//  - coefficients that are already significant get one refinement bit, modeled
//    by how many planes ago they became significant and by their neighbors;
//  - insignificant coefficients next to significant ones get one modeled bit;
//  - runs of the other coefficients are coded with adaptive Exp-Golomb codes;
//    each run ends at a newly significant coefficient.
// The sign follows when a coefficient becomes significant.
// The decoder reconstructs coefficients at the mean of their quantization
// interval (sent per class of magnitude), and the encoder measures its error exactly.
#pragma once

#include "bitstream.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace tthresh {

// Where each class of coefficients is reconstructed within its uncertainty interval, in 1/256ths
constexpr int kOffsets = 3;
using Offsets = std::array<uint8_t, kOffsets>;

// How the core will be coded: its quantization step, and its quantized magnitudes (bits 0-62) and signs (bit 63)
struct CorePlan {
    double step = 0;
    Offsets offsets = {};
    std::vector<uint64_t> Q;
    bool empty() const { return Q.empty(); }
    bool significant(size_t i) const { return Q[i] << 1; }  // Whether coefficient i will be nonzero after decoding
};

// Finds the coarsest step that keeps the squared error of `x` within
// `target_sse`. The error includes `other_error`, if given: any
// further error that depends on the plan (namely, the factors').
CorePlan plan_core(const std::vector<double>& x, double target_sse,
                   const std::function<double(const CorePlan&)>& other_error = {});

// Codes the core according to `plan`. Its bit planes go into independent
// segments (appended to `segments`) that can be decoded in parallel; the
// parameters go into `meta`. Overwrites `x` with the reconstruction the decoder will see.
void encode_core(Encoder& meta, std::vector<std::vector<uint8_t>>& segments, const CorePlan& plan,
                 std::vector<double>& x, const std::vector<size_t>& dims);
std::vector<double> decode_core(Decoder& meta, const std::vector<std::vector<uint8_t>>& segments, const std::vector<size_t>& dims);

// Factor matrices (column-major, `rows` x anything) are coded by prediction
// down each column, with a uniform quantizer of the given step (in data units)
double factor_error(const std::vector<double>& x, double step);  // Estimated squared error
void encode_factor(Encoder& meta, const std::vector<double>& x, size_t rows, double step);
std::vector<double> decode_factor(Decoder& meta, size_t rows, size_t cols);

}  // namespace tthresh
