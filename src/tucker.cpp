#include "tucker.hpp"

#include <algorithm>
#include <numeric>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tthresh {

using Eigen::Map;

static int n_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

size_t prod(const Dims& dims, size_t from, size_t to) {
    size_t p = 1;
    for (size_t i = from; i < to; ++i)
        p *= dims[i];
    return p;
}

// Mode k splits the tensor into B = prod(dims[k+1:]) contiguous slabs, each an
// A x n column-major matrix with A = prod(dims[:k]) and n = dims[k].
void mode_product(const double* in, const Dims& dims, size_t k, const MatrixXd& M, double* out) {
    const ptrdiff_t A = prod(dims, 0, k), B = prod(dims, k + 1, dims.size());
    const ptrdiff_t n = dims[k], m = M.rows();
    if (A == 1) {  // A single n x B matrix
        Map<MatrixXd>(out, m, B).noalias() = M * Map<const MatrixXd>(in, n, B);
        return;
    }
    const MatrixXd Mt = M.transpose();
    // Many slabs: one GEMM per thread. Few slabs: let Eigen parallelize each GEMM.
#pragma omp parallel for schedule(dynamic) if (B >= n_threads())
    for (ptrdiff_t b = 0; b < B; ++b)
        Map<MatrixXd>(out + b * A * m, A, m).noalias() = Map<const MatrixXd>(in + b * A * n, A, n) * Mt;
}

MatrixXd mode_gram(const double* in, const Dims& dims, size_t k) {
    const ptrdiff_t A = prod(dims, 0, k), B = prod(dims, k + 1, dims.size()), n = dims[k];
    // Split the work into row blocks of the slabs (columns when A == 1), so
    // that there is enough parallelism even when B is 1.
    const ptrdiff_t tasks_wanted = 8 * n_threads();
    const ptrdiff_t long_dim = (A == 1) ? B : A;
    const ptrdiff_t blocks = std::clamp<ptrdiff_t>(tasks_wanted / std::max<ptrdiff_t>(B, 1), 1, long_dim);
    const ptrdiff_t block = (long_dim + blocks - 1) / blocks;
    const ptrdiff_t n_tasks = (A == 1) ? blocks : B * blocks;

    MatrixXd G = MatrixXd::Zero(n, n);
#pragma omp parallel
    {
        MatrixXd local = MatrixXd::Zero(n, n);
#pragma omp for schedule(dynamic) nowait
        for (ptrdiff_t t = 0; t < n_tasks; ++t) {
            const ptrdiff_t start = (t % blocks) * block;
            const ptrdiff_t len = std::min(block, long_dim - start);
            if (len <= 0)
                continue;
            if (A == 1) {
                Map<const MatrixXd> X(in, n, B);
                local.selfadjointView<Eigen::Lower>().rankUpdate(X.middleCols(start, len));
            } else {
                Map<const MatrixXd> X(in + (t / blocks) * A * n, A, n);
                local.selfadjointView<Eigen::Lower>().rankUpdate(X.middleRows(start, len).transpose());
            }
        }
#pragma omp critical
        G += local;
    }
    return G.selfadjointView<Eigen::Lower>();
}

std::vector<MatrixXd> hosvd(std::vector<double>& data, const Dims& dims) {
    std::vector<MatrixXd> Us(dims.size());
    std::vector<double> tmp(data.size());
    for (size_t k = 0; k < dims.size(); ++k) {
        Eigen::SelfAdjointEigenSolver<MatrixXd> es(mode_gram(data.data(), dims, k));
        Us[k] = es.eigenvectors().rowwise().reverse();  // Eigen sorts ascending; we want descending
        mode_product(data.data(), dims, k, Us[k].transpose(), tmp.data());
        data.swap(tmp);
    }
    return Us;
}

std::vector<double> multi_mode_product(std::vector<double> data, Dims dims, const std::vector<MatrixXd>& Ms) {
    std::vector<size_t> order(dims.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return double(Ms[a].rows()) / Ms[a].cols() < double(Ms[b].rows()) / Ms[b].cols();
    });
    std::vector<double> out;
    for (size_t k : order) {
        if (Ms[k].cols() == 0 || numel(dims) == 0) {  // Rank 0 along some mode: result is all zeros
            for (size_t j = 0; j < dims.size(); ++j)
                dims[j] = Ms[j].rows();
            return std::vector<double>(numel(dims), 0.0);
        }
        Dims new_dims = dims;
        new_dims[k] = Ms[k].rows();
        out.resize(numel(new_dims));
        mode_product(data.data(), dims, k, Ms[k], out.data());
        data.swap(out);
        dims = new_dims;
    }
    return data;
}

}  // namespace tthresh
