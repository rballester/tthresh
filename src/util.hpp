// Internal helpers shared by compression and decompression
#pragma once

#include "tthresh.hpp"
#include "tucker.hpp"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tthresh {

// Compressed file layout (integers little-endian):
//   magic "TTH2", format version (u8), n (u8), sizes (n x u32), type (u8), core sizes (n x u32),
//   meta length (u64), segment count (u32), segment lengths (u64 each),
//   meta stream, segment streams.
// The meta stream (range coded) holds the core parameters and the factors;
// the segments hold the core's bit planes, split for parallel decoding.
inline constexpr char kMagic[4] = {'T', 'T', 'H', '2'};
// Bumped whenever the layout or the coding changes; decoders reject other versions
inline constexpr uint8_t kFormatVersion = format_version;

class ByteWriter {
public:
    template <class T>
    void put(T v) {
        for (size_t i = 0; i < sizeof(T); ++i)
            bytes.push_back(uint8_t(uint64_t(v) >> (8 * i)));
    }
    void append(const std::vector<uint8_t>& v) { bytes.insert(bytes.end(), v.begin(), v.end()); }
    std::vector<uint8_t> bytes;
};

class ByteReader {
public:
    explicit ByteReader(const std::vector<uint8_t>& v) : v_(v) {}
    template <class T>
    T get() {
        need(sizeof(T));
        uint64_t r = 0;
        for (size_t i = 0; i < sizeof(T); ++i)
            r |= uint64_t(v_[pos_++]) << (8 * i);
        return T(r);
    }
    std::vector<uint8_t> take(uint64_t n) {
        need(n);
        std::vector<uint8_t> r(v_.begin() + pos_, v_.begin() + pos_ + n);
        pos_ += n;
        return r;
    }

private:
    void need(uint64_t n) const {
        if (n > v_.size() - pos_)
            throw std::runtime_error("compressed data is truncated");
    }
    const std::vector<uint8_t>& v_;
    size_t pos_ = 0;
};

// Prints a step's name and, on destruction, its duration (if verbose)
class Step {
public:
    Step(bool verbose, const std::string& name) : verbose_(verbose), start_(std::chrono::steady_clock::now()) {
        if (verbose_)
            std::cout << name << "... " << std::flush;
    }
    ~Step() {
        if (verbose_)
            std::cout << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count()
                      << " ms" << std::endl;
    }

private:
    bool verbose_;
    std::chrono::steady_clock::time_point start_;
};

// Element i of a tensor, as a double
inline double value_at(const Tensor& t, size_t i) {
    auto get = [&](auto v) {
        std::memcpy(&v, t.bytes.data() + i * sizeof(v), sizeof(v));
        return double(v);
    };
    switch (t.type) {
    case DType::UInt8: return get(uint8_t());
    case DType::UInt16: return get(uint16_t());
    case DType::Int32: return get(int32_t());
    case DType::Float32: return get(float());
    case DType::Float64: return get(double());
    }
    return 0;
}

// Norms of the slices of `core` along each mode, computed in a fixed order
// (so that encoder and decoder get bit-identical results)
std::vector<std::vector<double>> slice_norms(const std::vector<double>& core, const Dims& dims);

// Rank along each mode: one past the last slice with nonzero norm
std::vector<size_t> ranks_from_norms(const std::vector<std::vector<double>>& norms);

// Sub-tensor of the first `ranks` indices along each mode
std::vector<double> crop(const std::vector<double>& x, const Dims& dims, const std::vector<size_t>& ranks);

}  // namespace tthresh
