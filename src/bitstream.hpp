// Binary range coder (LZMA style, carry-less with byte cache) with adaptive
// probability models, plus direct (equiprobable) bits.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace tthresh {

// Adaptive probability that the next bit is 0. Mixes a fast and a slow
// estimator, which adapts quickly at first yet stays precise on stationary data.
struct BitModel {
    static constexpr int kBits = 15;
    static constexpr uint32_t kOne = 1u << kBits;
    uint16_t fast = kOne / 2, slow = kOne / 2;

    uint32_t p0() const { return (uint32_t(fast) + slow) >> 1; }
    void update(int bit) {
        if (bit) {
            fast -= fast >> 4;
            slow -= slow >> 7;
        } else {
            fast += (kOne - fast) >> 4;
            slow += (kOne - slow) >> 7;
        }
    }
};

// Ideal code length in bits of coding `bit` with model m (for rate estimates).
double cost_bits(const BitModel& m, int bit);

class Encoder {
public:
    void encode(BitModel& m, int bit) {
        const uint32_t bound = (range_ >> BitModel::kBits) * m.p0();
        if (bit) {
            low_ += bound;
            range_ -= bound;
        } else {
            range_ = bound;
        }
        m.update(bit);
        normalize();
    }
    // `nbits` equiprobable bits of `value`, most significant first (nbits <= 64)
    void put(uint64_t value, int nbits) {
        while (nbits > 0) {
            const int chunk = nbits > 16 ? 16 : nbits;
            nbits -= chunk;
            const uint32_t v = uint32_t(value >> nbits) & ((1u << chunk) - 1);
            range_ >>= chunk;  // range_ >= 2^24 before, so >= 2^8 after
            low_ += uint64_t(range_) * v;
            normalize();
        }
    }
    void put_double(double x) {
        uint64_t u;
        std::memcpy(&u, &x, sizeof u);
        put(u, 64);
    }
    std::vector<uint8_t> finish() {
        for (int i = 0; i < 5; ++i)
            shift_low();
        return std::move(out_);
    }
    // Approximate number of bits produced so far
    double bits() const { return 8.0 * (out_.size() + cache_size_) + 32 - std::log2(double(range_)); }

private:
    void normalize() {
        while (range_ < (1u << 24)) {
            range_ <<= 8;
            shift_low();
        }
    }
    void shift_low() {
        if (uint32_t(low_) < 0xFF000000u || (low_ >> 32) != 0) {
            const uint8_t carry = uint8_t(low_ >> 32);
            uint8_t temp = cache_;
            do {
                out_.push_back(uint8_t(temp + carry));
                temp = 0xFF;
            } while (--cache_size_ != 0);
            cache_ = uint8_t(low_ >> 24);
        }
        ++cache_size_;
        low_ = (low_ & 0x00FFFFFFu) << 8;
    }

    uint64_t low_ = 0;
    uint32_t range_ = 0xFFFFFFFFu;
    uint8_t cache_ = 0;
    uint64_t cache_size_ = 1;
    std::vector<uint8_t> out_;
};

// Same interface as Encoder, but only adds up the ideal code length
struct CostCounter {
    double total = 0;
    void encode(BitModel& m, int bit) {
        total += cost_bits(m, bit);
        m.update(bit);
    }
    void put(uint64_t, int nbits) { total += nbits; }
    double bits() const { return total; }
};

class Decoder {
public:
    Decoder(const uint8_t* data, size_t size) : p_(data), end_(data + size) {
        for (int i = 0; i < 5; ++i)
            code_ = (code_ << 8) | next_byte();
    }
    int decode(BitModel& m) {
        const uint32_t bound = (range_ >> BitModel::kBits) * m.p0();
        int bit;
        if (code_ < bound) {
            range_ = bound;
            bit = 0;
        } else {
            code_ -= bound;
            range_ -= bound;
            bit = 1;
        }
        m.update(bit);
        normalize();
        return bit;
    }
    uint64_t get(int nbits) {
        uint64_t value = 0;
        while (nbits > 0) {
            const int chunk = nbits > 16 ? 16 : nbits;
            nbits -= chunk;
            range_ >>= chunk;
            const uint32_t v = code_ / range_;
            if (v >> chunk)
                throw std::runtime_error("corrupt compressed stream");
            code_ -= v * range_;
            value = (value << chunk) | v;
            normalize();
        }
        return value;
    }
    double get_double() {
        const uint64_t u = get(64);
        double x;
        std::memcpy(&x, &u, sizeof x);
        return x;
    }

private:
    void normalize() {
        while (range_ < (1u << 24)) {
            range_ <<= 8;
            code_ = (code_ << 8) | next_byte();
        }
    }
    uint8_t next_byte() { return p_ < end_ ? *p_++ : 0; }  // Past the end: zeros (the encoder flushed enough)

    const uint8_t* p_;
    const uint8_t* end_;
    uint32_t code_ = 0;
    uint32_t range_ = 0xFFFFFFFFu;
};

}  // namespace tthresh
