// tthresh: tensor compression for multidimensional visual data.
//
// Ballester-Ripoll, Lindstrom and Pajarola, "TTHRESH: Tensor Compression for
// Multidimensional Visual Data", IEEE TVCG 26(9), 2020.
//
// Licensed under the LGPLv3.0 (https://github.com/rballester/tthresh/blob/master/LICENSE)
#pragma once

#include "slice.hpp"
#include "version.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace tthresh {

// Release version (semantic versioning), e.g. "2.0.0". The compressed format has
// its own version, stored in every file: a release can only read its own format.
inline constexpr const char* version = TTHRESH_VERSION;
inline constexpr uint8_t format_version = 1;

enum class DType : uint8_t { UInt8 = 0, UInt16 = 1, Int32 = 2, Float32 = 3, Float64 = 4 };
size_t dtype_size(DType t);
DType dtype_from_name(const std::string& name);  // "uchar", "ushort", "int", "float", "double"

// Target accuracy: relative error ||x - y|| / ||x||, RMSE, or PSNR in dB with
// the peak defined as half the data range (tthresh's historical convention).
enum class Target { Eps, RMSE, PSNR };

struct Tensor {
    std::vector<uint32_t> sizes;  // First index varies fastest
    DType type = DType::Float64;
    std::vector<uint8_t> bytes;   // Raw values of `type`, in native byte order
};

struct CompressOptions {
    Target target = Target::PSNR;
    double value = 40;
    bool verbose = false;
};

struct DecompressOptions {
    std::vector<Slice> cutout;  // One per mode; missing ones mean "everything"
    bool autocrop = false;      // Restrict to the bounding box of the nonzero factor rows
    bool verbose = false;
};

std::vector<uint8_t> compress(const Tensor& input, const CompressOptions& opts);
Tensor decompress(const std::vector<uint8_t>& compressed, DecompressOptions opts);

// Error statistics of `approx` against `reference` (same sizes and type)
struct ErrorStats {
    double eps, rmse, psnr;
};
ErrorStats compare(const Tensor& reference, const Tensor& approx);

}  // namespace tthresh
