#include "bitstream.hpp"

#include <algorithm>
#include <array>

namespace tthresh {

double cost_bits(const BitModel& m, int bit) {
    static const std::array<double, 4097> table = [] {
        std::array<double, 4097> t{};
        for (int i = 0; i <= 4096; ++i)
            t[i] = -std::log2(std::max(i, 1) / 4096.0);
        return t;
    }();
    const uint32_t p0 = m.p0();
    return table[(bit ? BitModel::kOne - p0 : p0) >> (BitModel::kBits - 12)];
}

}  // namespace tthresh
