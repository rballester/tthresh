// Tucker decomposition (HOSVD) and tensor-times-matrix products.
//
// Tensors are flat arrays in Fortran order (first index varies fastest).
// Products work directly on that layout as batches of GEMMs, so no unfolding
// is ever materialized.
#pragma once

#include <Eigen/Dense>
#include <cstddef>
#include <vector>

namespace tthresh {

using Eigen::MatrixXd;
using Dims = std::vector<size_t>;

size_t prod(const Dims& dims, size_t from, size_t to);
inline size_t numel(const Dims& dims) { return prod(dims, 0, dims.size()); }

// out = in x_k M: contracts mode k of `in` (sizes `dims`) with the columns of M.
// M is m x dims[k]; out has sizes `dims` with dims[k] replaced by m.
void mode_product(const double* in, const Dims& dims, size_t k, const MatrixXd& M, double* out);

// Gram matrix X_(k) X_(k)^T of the mode-k unfolding (dims[k] x dims[k]).
MatrixXd mode_gram(const double* in, const Dims& dims, size_t k);

// HOSVD: overwrites `data` with the core and returns the orthogonal factors,
// whose columns are sorted by decreasing singular value.
std::vector<MatrixXd> hosvd(std::vector<double>& data, const Dims& dims);

// Applies `Ms[k]` along every mode k (any order: products along different modes commute).
// Modes that shrink the tensor most are processed first, to keep intermediates small.
std::vector<double> multi_mode_product(std::vector<double> data, Dims dims, const std::vector<MatrixXd>& Ms);

}  // namespace tthresh
