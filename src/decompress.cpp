#include "coder.hpp"
#include "util.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace tthresh {

namespace {

constexpr double kAutocropThreshold = 1e-10;  // Rows of a factor with smaller squared norm are cropped away

template <class T>
void from_doubles(const std::vector<double>& x, uint8_t* out) {
#pragma omp parallel for schedule(static)
    for (ptrdiff_t i = 0; i < ptrdiff_t(x.size()); ++i) {
        T v;
        if constexpr (std::is_integral_v<T>)  // Round and clamp to the type's range
            v = T(std::round(std::clamp(x[i], double(std::numeric_limits<T>::lowest()), double(std::numeric_limits<T>::max()))));
        else
            v = T(x[i]);
        std::memcpy(out + i * sizeof(T), &v, sizeof(T));
    }
}

}  // namespace

Tensor decompress(const std::vector<uint8_t>& compressed, DecompressOptions opts) {
    ByteReader in(compressed);
    for (char c : kMagic)
        if (in.get<uint8_t>() != uint8_t(c))
            throw std::runtime_error("not a tthresh 2 compressed file (files from older versions are not supported)");
    const size_t n = in.get<uint8_t>();
    Tensor out;
    for (size_t k = 0; k < n; ++k)
        out.sizes.push_back(in.get<uint32_t>());
    out.type = DType(in.get<uint8_t>());
    dtype_size(out.type);  // Validates the type
    const Dims dims(out.sizes.begin(), out.sizes.end());
    Dims core_dims(n);  // After ST-HOSVD truncation
    for (size_t k = 0; k < n; ++k)
        if ((core_dims[k] = in.get<uint32_t>()) > dims[k])
            throw std::runtime_error("corrupt compressed stream");
    const uint64_t meta_size = in.get<uint64_t>();
    std::vector<uint64_t> segment_sizes(in.get<uint32_t>());
    for (auto& s : segment_sizes)
        s = in.get<uint64_t>();
    const std::vector<uint8_t> meta_bytes = in.take(meta_size);
    std::vector<std::vector<uint8_t>> segments;
    for (uint64_t s : segment_sizes)
        segments.push_back(in.take(s));
    Decoder meta(meta_bytes.data(), meta_bytes.size());

    if (opts.cutout.size() > n)
        throw std::invalid_argument("more slicings than tensor dimensions");
    const bool whole = opts.cutout.empty();
    opts.cutout.resize(n);
    for (size_t k = 0; k < n; ++k)
        opts.cutout[k].update(int32_t(dims[k]));
    if (opts.verbose) {
        std::cout << "\n/***** Decompression: " << n << "D tensor of size " << dims[0];
        for (size_t k = 1; k < n; ++k)
            std::cout << " x " << dims[k];
        std::cout << " *****/\n\n";
    }

    std::vector<double> core;
    std::vector<size_t> ranks;
    std::vector<std::vector<double>> norms;
    {
        Step step(opts.verbose, "Decoding core");
        core = decode_core(meta, segments, numel(core_dims));
        segments.clear();
        norms = slice_norms(core, core_dims);
        ranks = ranks_from_norms(norms);
        core = crop(core, core_dims, ranks);
    }
    if (opts.verbose) {
        std::cout << "Compressed tensor ranks:";
        for (size_t r : ranks)
            std::cout << " " << r;
        std::cout << "\n";
    }

    std::vector<MatrixXd> Us(n);
    {
        Step step(opts.verbose, "Decoding factors");
        for (size_t k = 0; k < n; ++k) {
            const std::vector<double> w = decode_factor(meta, dims[k], ranks[k]);
            Us[k] = Eigen::Map<const MatrixXd>(w.data(), dims[k], ranks[k]);
            for (size_t j = 0; j < ranks[k]; ++j)
                Us[k].col(j) *= norms[k][j] > 0 ? 1 / norms[k][j] : 0.0;
        }
    }

    if (opts.autocrop) {
        std::cout << "autocrop =";
        for (size_t k = 0; k < n; ++k) {
            int32_t first = 0, last = 0;
            bool found = false;
            for (int32_t i = 0; i < Us[k].rows(); ++i) {
                if (Us[k].row(i).squaredNorm() > kAutocropThreshold) {
                    if (!found)
                        first = i;
                    found = true;
                    last = i + 1;
                }
            }
            opts.cutout[k].start = first;
            opts.cutout[k].stop = last;
            std::cout << " " << first << ":" << last;
        }
        std::cout << std::endl;
    }

    std::vector<MatrixXd> Ms(n);
    for (size_t k = 0; k < n; ++k) {
        Ms[k] = opts.cutout[k].is_standard() ? Us[k] : MatrixXd(opts.cutout[k].matrix() * Us[k]);
        out.sizes[k] = uint32_t(Ms[k].rows());
    }
    if (opts.verbose && !whole) {
        std::cout << "Output size: " << out.sizes[0];
        for (size_t k = 1; k < n; ++k)
            std::cout << " x " << out.sizes[k];
        std::cout << "\n";
    }

    std::vector<double> result;
    {
        Step step(opts.verbose, "Reconstructing tensor");
        result = multi_mode_product(std::move(core), Dims(ranks.begin(), ranks.end()), Ms);
    }
    out.bytes.resize(result.size() * dtype_size(out.type));
    switch (out.type) {
    case DType::UInt8: from_doubles<uint8_t>(result, out.bytes.data()); break;
    case DType::UInt16: from_doubles<uint16_t>(result, out.bytes.data()); break;
    case DType::Int32: from_doubles<int32_t>(result, out.bytes.data()); break;
    case DType::Float32: from_doubles<float>(result, out.bytes.data()); break;
    case DType::Float64: from_doubles<double>(result, out.bytes.data()); break;
    }
    return out;
}

ErrorStats compare(const Tensor& reference, const Tensor& approx) {
    if (reference.sizes != approx.sizes || reference.type != approx.type)
        throw std::invalid_argument("tensors to compare differ in size or type");
    const size_t size = reference.bytes.size() / dtype_size(reference.type);
    double sse = 0, sumsq = 0, lo = std::numeric_limits<double>::infinity(), hi = -lo;
    for (size_t i = 0; i < size; ++i) {
        const double a = value_at(reference, i), b = value_at(approx, i);
        sse += (a - b) * (a - b);
        sumsq += a * a;
        lo = std::min(lo, a);
        hi = std::max(hi, a);
    }
    ErrorStats s;
    s.eps = sumsq > 0 ? std::sqrt(sse / sumsq) : 0;
    s.rmse = std::sqrt(sse / size);
    s.psnr = 20 * std::log10((hi - lo) / (2 * s.rmse));
    return s;
}

}  // namespace tthresh
