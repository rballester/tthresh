// Coding of the Tucker core (by bit planes) and the factor matrices (by prediction).
//
// Core magnitudes are scaled so that the largest one has its top bit in plane 62,
// then coded plane by plane, from the most significant down. Within a plane:
//  - coefficients that are already significant get one refinement bit,
//    modeled by how many planes ago they became significant;
//  - runs of still-insignificant coefficients are coded with adaptive
//    Exp-Golomb codes; each run ends at a newly significant coefficient,
//    whose sign follows.
// The decoder reconstructs each significant coefficient at the midpoint of
// its uncertainty interval, and the encoder measures its error exactly.
#pragma once

#include "bitstream.hpp"

#include <cstdint>
#include <vector>

namespace tthresh {

// How the core will be coded: its quantized magnitudes (bits 0-62) and signs
// (bit 63), and the last plane L, coded only for the first bp coefficients
// (planes above L are coded for all of them).
struct CorePlan {
    int exponent = 0;  // Largest magnitude is in [2^exponent, 2^(exponent+1))
    double scale = 0;  // Factor that maps magnitudes to integers with the largest in plane 62
    std::vector<uint64_t> Q;
    int L = 0;
    size_t bp = 0;
    bool empty() const { return Q.empty(); }
    bool significant(size_t i) const;  // Whether coefficient i will be nonzero after decoding
    double step() const;               // Quantization step of the last plane, in data units
};

// Plans the coarsest plane/breakpoint that keeps the squared error of `x`
// within `target_sse`, and returns that error
CorePlan plan_core(const std::vector<double>& x, double target_sse);
double replan_core(CorePlan& plan, const std::vector<double>& x, double target_sse);

// Codes the core according to `plan`. Its bit planes go into independent
// segments (appended to `segments`) that can be decoded in parallel; the
// parameters go into `meta`. Overwrites `x` with the reconstruction the decoder will see.
void encode_core(Encoder& meta, std::vector<std::vector<uint8_t>>& segments, const CorePlan& plan,
                 std::vector<double>& x);
std::vector<double> decode_core(Decoder& meta, const std::vector<std::vector<uint8_t>>& segments, size_t size);

// Factor matrices (column-major, `rows` x anything) are coded by prediction
// down each column, with a uniform quantizer of the given step (in data units)
double factor_error(const std::vector<double>& x, double step);  // Estimated squared error
void encode_factor(Encoder& meta, const std::vector<double>& x, size_t rows, double step);
std::vector<double> decode_factor(Decoder& meta, size_t rows, size_t cols);

}  // namespace tthresh
