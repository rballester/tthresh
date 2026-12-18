// Cutouts/downsampling along one tensor mode, in NumPy-like notation
// (start:stop:step), with ':' for plain subsampling, '/' for box filtering
// and 'l' for Lanczos-2 filtering.
#pragma once

#include <Eigen/Dense>
#include <cstdint>
#include <ostream>
#include <string>

namespace tthresh {

enum class Reduction { Downsampling, Box, Lanczos };

class Slice {
public:
    Slice() = default;  // The whole range, i.e. 0:-1:1
    explicit Slice(const std::string& description);

    // Resolves defaults and negative indices against the actual mode size
    void update(int32_t size);
    int32_t get_size() const;  // Number of output elements
    bool is_standard() const;  // Whether it selects everything, unfiltered

    // Matrix (output size x mode size) that applies this slice along a mode.
    // Errors if the slice is out of range or infeasible.
    Eigen::MatrixXd matrix() const;

    int32_t start = 0, stop = -1, step = 1;
    Reduction reduction = Reduction::Downsampling;

    friend std::ostream& operator<<(std::ostream& os, const Slice& s);

private:
    int32_t size_ = INT32_MAX;
};

}  // namespace tthresh
