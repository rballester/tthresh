#include "slice.hpp"

#include <cmath>
#include <numbers>
#include <sstream>
#include <stdexcept>

namespace tthresh {

Slice::Slice(const std::string& description) {
    auto fail = [&] { throw std::invalid_argument("Slicing argument \"" + description + "\" not understood"); };
    char delim = 0;
    for (auto [c, r] : {std::pair{':', Reduction::Downsampling}, {'/', Reduction::Box}, {'l', Reduction::Lanczos}}) {
        if (description.find(c) == std::string::npos)
            continue;
        if (delim)
            fail();
        delim = c;
        reduction = r;
    }
    constexpr int32_t unset = INT32_MAX;
    int32_t points[3] = {unset, unset, 1};
    std::stringstream ss(description);
    std::string token;
    int n_parts = 0;
    while (std::getline(ss, token, delim ? delim : '\0')) {
        if (++n_parts > 3)
            fail();
        if (token.empty())
            continue;
        size_t used = 0;
        try {
            points[n_parts - 1] = std::stoi(token, &used);
        } catch (const std::exception&) {
            fail();
        }
        if (used != token.size())
            fail();
    }
    if (n_parts == 0)
        fail();
    if (n_parts == 1 && description.back() != delim)  // E.g. "3": a single index
        points[1] = points[0] + 1;
    step = points[2];
    if (step == 0)
        fail();
    start = points[0] != unset ? points[0] : (step > 0 ? 0 : -1);
    stop = points[1] != unset ? points[1] : -1;
}

void Slice::update(int32_t size) {
    if (start == -1)
        start = size - 1;
    else if (step > 0 && stop == -1)
        stop = size;
    size_ = size;
}

int32_t Slice::get_size() const { return int32_t(std::ceil((stop - start) / double(step))); }

bool Slice::is_standard() const {
    return start == 0 && (stop == -1 || stop == size_) && step == 1 && reduction == Reduction::Downsampling;
}

Eigen::MatrixXd Slice::matrix() const {
    const int32_t rows = size_;
    if (start < 0 || stop > rows || start >= rows)
        throw std::invalid_argument("the slicing falls out of the tensor size range");
    const int32_t sign = step > 0 ? 1 : -1;
    if ((sign < 0 && start < stop) || (sign > 0 && start > stop))
        throw std::invalid_argument("unfeasible slicing");

    const int32_t n = get_size();
    Eigen::MatrixXd C = Eigen::MatrixXd::Zero(n, rows);
    for (int32_t i = 0; i < n; ++i) {
        const int32_t center = start + i * step;
        switch (reduction) {
        case Reduction::Downsampling:
            C(i, center) = 1;
            break;
        case Reduction::Box: {  // Average over the step's window, clamped to the domain
            const int32_t lo = std::clamp(center - step / 2, 0, rows), hi = std::clamp(center + (step - step / 2), 0, rows);
            const int32_t a = std::min(lo, hi), b = std::max(lo, hi);
            for (int32_t j = a; j < b; ++j)
                C(i, j) = 1.0 / (b - a);
            break;
        }
        case Reduction::Lanczos: {  // Lanczos-2 kernel stretched by the step, normalized to sum 1
            const double width = std::abs(step), a = 2 * width;
            const int32_t lo = std::max(int32_t(std::ceil(center - a)), 0), hi = std::min(int32_t(std::floor(center + a)), rows - 1);
            double sum = 0;
            for (int32_t j = lo; j <= hi; ++j) {
                const double x = (j - center) / width;
                const double k = x == 0 ? 1 : 2 * std::sin(std::numbers::pi * x) * std::sin(std::numbers::pi * x / 2) /
                                                  (std::numbers::pi * std::numbers::pi * x * x);
                C(i, j) = k;
                sum += k;
            }
            C.row(i) /= sum;
            break;
        }
        }
    }
    return C;
}

std::ostream& operator<<(std::ostream& os, const Slice& s) {
    const char delim = s.reduction == Reduction::Box ? '/' : s.reduction == Reduction::Lanczos ? 'l' : ':';
    return os << s.start << delim << s.stop << delim << s.step;
}

}  // namespace tthresh
