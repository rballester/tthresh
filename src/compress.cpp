#include "coder.hpp"
#include "util.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace tthresh {

size_t dtype_size(DType t) {
    switch (t) {
    case DType::UInt8: return 1;
    case DType::UInt16: return 2;
    case DType::Int32: return 4;
    case DType::Float32: return 4;
    case DType::Float64: return 8;
    }
    throw std::invalid_argument("unknown data type");
}

DType dtype_from_name(const std::string& name) {
    if (name == "uchar") return DType::UInt8;
    if (name == "ushort") return DType::UInt16;
    if (name == "int") return DType::Int32;
    if (name == "float") return DType::Float32;
    if (name == "double") return DType::Float64;
    throw std::invalid_argument("Unrecognized I/O type \"" + name +
                                "\". Supported are: \"uchar\", \"ushort\", \"int\", \"float\", \"double\"");
}

std::vector<std::vector<double>> slice_norms(const std::vector<double>& core, const Dims& dims) {
    const size_t n = dims.size(), rows = dims[0] ? core.size() / dims[0] : 0;
    constexpr size_t kChunks = 256;
    std::vector<std::vector<std::vector<double>>> partial(kChunks);
#pragma omp parallel for schedule(static)
    for (ptrdiff_t c = 0; c < ptrdiff_t(kChunks); ++c) {
        auto& acc = partial[c];
        for (size_t k = 0; k < n; ++k)
            acc.emplace_back(dims[k], 0.0);
        const size_t r0 = rows * c / kChunks, r1 = rows * (c + 1) / kChunks;
        std::vector<size_t> idx(n, 0);  // Multi-index of row r0 along modes 1..n-1
        for (size_t k = 1, r = r0; k < n; r /= dims[k], ++k)
            idx[k] = r % dims[k];
        for (size_t r = r0; r < r1; ++r) {
            const double* row = core.data() + r * dims[0];
            double row_sum = 0;
            for (size_t i = 0; i < dims[0]; ++i) {
                const double v2 = row[i] * row[i];
                acc[0][i] += v2;
                row_sum += v2;
            }
            for (size_t k = 1; k < n; ++k)
                acc[k][idx[k]] += row_sum;
            for (size_t k = 1; k < n && ++idx[k] == dims[k]; ++k)
                idx[k] = 0;
        }
    }
    std::vector<std::vector<double>> norms(n);
    for (size_t k = 0; k < n; ++k) {
        norms[k].assign(dims[k], 0.0);
        for (const auto& acc : partial)
            for (size_t i = 0; i < dims[k]; ++i)
                norms[k][i] += acc[k][i];
        for (double& v : norms[k])
            v = std::sqrt(v);
    }
    return norms;
}

std::vector<size_t> ranks_from_norms(const std::vector<std::vector<double>>& norms) {
    std::vector<size_t> ranks;
    for (const auto& v : norms) {
        size_t r = v.size();
        while (r > 0 && v[r - 1] == 0)
            --r;
        ranks.push_back(r);
    }
    return ranks;
}

std::vector<double> crop(const std::vector<double>& x, const Dims& dims, const std::vector<size_t>& ranks) {
    const Dims out_dims(ranks.begin(), ranks.end());
    std::vector<double> out(numel(out_dims));
    if (out.empty())
        return out;
    const size_t rows = out.size() / ranks[0];
#pragma omp parallel for schedule(static)
    for (ptrdiff_t r = 0; r < ptrdiff_t(rows); ++r) {
        size_t src = 0, stride = dims[0];  // Offset of output row r in x
        for (size_t k = 1, rem = r; k < dims.size(); rem /= ranks[k], stride *= dims[k], ++k)
            src += (rem % ranks[k]) * stride;
        std::copy_n(x.data() + src, ranks[0], out.data() + r * ranks[0]);
    }
    return out;
}

namespace {

// Leading `rank` columns of U, each weighted by the norm of its core slice, so
// that its quantization error maps to error in the data
std::vector<double> weighted_factor(const MatrixXd& U, const std::vector<double>& norms, size_t rank) {
    MatrixXd Uw = U.leftCols(rank);
    for (size_t j = 0; j < rank; ++j)
        Uw.col(j) *= norms[j];
    return std::vector<double>(Uw.data(), Uw.data() + Uw.size());
}

// Quantization step for the factors. Their columns are weighted by the core
// slice norms, so their errors are on the same scale as the core's. In theory equal
// steps are best at high rates; in practice slightly finer factors cost next
// to nothing there, and save several percent at low rates.
double factor_step(const CorePlan& plan) { return 0.75 * plan.step; }

// Estimated squared error of the decompressed tensor due to coding the weighted factors.
// The errors of different factors are taken as independent, except for
// how much they scale the leading component: there they multiply, which matters
// when that component is most of the data (e.g. its mean) and the step is coarse.
double factors_error(const std::vector<std::vector<double>>& factors, const Dims& sizes, double step) {
    double sum = 0, product = 1, squares = 0, weight = 0;
    for (size_t k = 0; k < factors.size(); ++k) {
        sum += factor_error(factors[k], step);
        double energy = 0, scaled = 0;
        for (size_t i = 0; i < std::min(sizes[k], factors[k].size()); ++i) {
            const double x = factors[k][i];
            energy += x * x;
            scaled += x * step * std::round(x / step);
        }
        if (energy == 0)
            continue;
        weight = std::max(weight, energy);
        const double gain = scaled / energy;
        product *= gain;
        squares += (gain - 1) * (gain - 1);
    }
    return sum + weight * std::max((product - 1) * (product - 1) - squares, 0.0);
}

// Ranks the core will have once decoded according to `plan`
std::vector<size_t> significant_ranks(const CorePlan& plan, const Dims& dims) {
    const size_t n = dims.size(), rows = plan.Q.size() / dims[0];
    std::vector<size_t> ranks(n, 0);
#pragma omp parallel
    {
        std::vector<size_t> local(n, 0), idx(n, 0);
#pragma omp for schedule(static)
        for (ptrdiff_t r = 0; r < ptrdiff_t(rows); ++r) {
            size_t last = 0;  // One past the last significant coefficient in this row
            for (size_t i = 0; i < dims[0]; ++i)
                if (plan.significant(r * dims[0] + i))
                    last = i + 1;
            if (!last)
                continue;
            local[0] = std::max(local[0], last);
            for (size_t k = 1, rem = r; k < n; rem /= dims[k], ++k)
                local[k] = std::max(local[k], rem % dims[k] + 1);
        }
#pragma omp critical
        for (size_t k = 0; k < n; ++k)
            ranks[k] = std::max(ranks[k], local[k]);
    }
    return ranks;
}

// Integer outputs are rounded, which changes the error: it adds about 1/12 to
// the MSE when errors are large, but snaps small errors to zero. Returns the
// MSE before rounding whose expected MSE after rounding is `mse`, modeling
// errors as Laplacian (heavier tailed, hence more conservative, than Gaussian).
double mse_before_rounding(double mse) {
    if (mse > 1e4)
        return mse - 1.0 / 12;
    auto after = [](double var) {  // E[round(e)^2] = sum_k (2k-1) P(|e| >= k-1/2)
        const double b = std::sqrt(2 / var);
        double s = 0;
        for (int k = 1; k < 100000; ++k) {
            const double t = (2 * k - 1) * std::exp(-b * (k - 0.5));
            s += t;
            if (t < 1e-18 * s)
                break;
        }
        return s;
    };
    double lo = 0, hi = 4 * std::max(mse, 1.0);
    for (int i = 0; i < 100; ++i) {
        const double mid = (lo + hi) / 2;
        (after(mid) <= mse ? lo : hi) = mid;
    }
    return lo;
}

template <class T>
void to_doubles(const uint8_t* bytes, size_t n, double* out) {
#pragma omp parallel for schedule(static)
    for (ptrdiff_t i = 0; i < ptrdiff_t(n); ++i) {
        T v;
        std::memcpy(&v, bytes + i * sizeof(T), sizeof(T));
        out[i] = double(v);
    }
}

std::vector<double> to_doubles(const Tensor& t, size_t n) {
    std::vector<double> x(n);
    switch (t.type) {
    case DType::UInt8: to_doubles<uint8_t>(t.bytes.data(), n, x.data()); break;
    case DType::UInt16: to_doubles<uint16_t>(t.bytes.data(), n, x.data()); break;
    case DType::Int32: to_doubles<int32_t>(t.bytes.data(), n, x.data()); break;
    case DType::Float32: to_doubles<float>(t.bytes.data(), n, x.data()); break;
    case DType::Float64: to_doubles<double>(t.bytes.data(), n, x.data()); break;
    }
    return x;
}

}  // namespace

namespace {

// HOSVD, planning and coding of `core` (the input, as doubles) so that its squared error is at most `sse`
// Plans and codes a Tucker decomposition (core of sizes `dims`, factors `Us`)
// so that the coding error is at most `sse`
std::vector<uint8_t> encode_decomposition(std::vector<double> core, const Dims& dims, const std::vector<MatrixXd>& Us,
                                          const Tensor& input, double sse, bool verbose) {
    const size_t n = dims.size();

    // The factors are quantized with a step tied to the core's, so
    // one step is sought that keeps their joint error within the target
    CorePlan plan;
    {
        Step step(verbose, "Planning");
        const auto norms = slice_norms(core, dims);
        const Dims sizes(input.sizes.begin(), input.sizes.end());
        plan = plan_core(core, sse, [&](const CorePlan& p) {
            const auto ranks = significant_ranks(p, dims);
            std::vector<std::vector<double>> factors;
            for (size_t k = 0; k < n; ++k)
                factors.push_back(weighted_factor(Us[k], norms[k], ranks[k]));
            return factors_error(factors, sizes, factor_step(p));
        });
    }

    Encoder meta;
    std::vector<std::vector<uint8_t>> segments;
    {
        Step step(verbose, "Encoding core");
        encode_core(meta, segments, plan, core, dims);
    }

    const auto norms = slice_norms(core, dims);
    const auto ranks = ranks_from_norms(norms);
    if (verbose) {
        std::cout << "Compressed tensor ranks:";
        for (size_t r : ranks)
            std::cout << " " << r;
        std::cout << "\n";
    }
    {
        Step step(verbose, "Encoding factors");
        for (size_t k = 0; k < n; ++k)
            encode_factor(meta, weighted_factor(Us[k], norms[k], ranks[k]), input.sizes[k], factor_step(plan));
    }

    const std::vector<uint8_t> meta_bytes = meta.finish();
    if (verbose) {
        size_t core_bytes = 0;
        for (const auto& s : segments)
            core_bytes += s.size();
        std::cout << "Core: " << core_bytes << " bytes in " << segments.size() << " segment(s); factors and parameters: "
                  << meta_bytes.size() << " bytes\n";
    }

    ByteWriter out;
    for (char c : kMagic)
        out.put(uint8_t(c));
    out.put(kFormatVersion);
    out.put(uint8_t(n));
    for (uint32_t s : input.sizes)
        out.put(s);
    out.put(uint8_t(input.type));
    for (size_t s : dims)
        out.put(uint32_t(s));
    out.put(uint64_t(meta_bytes.size()));
    out.put(uint32_t(segments.size()));
    for (const auto& s : segments)
        out.put(uint64_t(s.size()));
    out.append(meta_bytes);
    for (const auto& s : segments)
        out.append(s);
    return std::move(out.bytes);
}

// Ranks that drop trailing slices of an HOSVD core, mode by mode, while their
// energy fits in an equal share of `budget`
std::vector<size_t> truncated_ranks(const std::vector<std::vector<double>>& norms, double budget) {
    std::vector<size_t> ranks;
    for (const auto& nk : norms) {
        double acc = 0;
        size_t r = nk.size();
        for (; r > 1 && acc + nk[r - 1] * nk[r - 1] <= budget / double(norms.size()); --r)
            acc += nk[r - 1] * nk[r - 1];
        ranks.push_back(r);
    }
    return ranks;
}

double energy(const std::vector<double>& x) {
    double e = 0;
    for (double v : x)
        e += v * v;
    return e;
}

// Like ATC (Baert and Vannieuwenhoven, 2023), part of the error budget may go to
// dropping singular vectors before quantization. That pays off only at low rates
// (under about 1 bit per value), and by an amount that depends on the data, so
// there larger fractions are tried while they keep shrinking the output. As smaller
// cores are also faster to decode, outputs up to 0.5% larger than the smallest are accepted.
std::vector<uint8_t> encode_tensor(std::vector<double> core, const Tensor& input, double sse, bool verbose) {
    Dims dims(input.sizes.begin(), input.sizes.end());
    std::vector<MatrixXd> Us;
    {
        Step step(verbose, "Tucker decomposition");
        Us = hosvd(core, dims);
    }
    const auto norms = slice_norms(core, dims);
    const double total = energy(core);
    std::vector<uint8_t> best = encode_decomposition(std::move(core), dims, Us, input, sse, verbose);
    size_t smallest = best.size();
    for (double fraction : {0.25, 0.5}) {
        if (best.size() >= numel(dims) / 8.0)  // Only at low rates: under 1 bit per value
            break;
        const auto ranks = truncated_ranks(norms, fraction * sse);
        const Dims kept(ranks.begin(), ranks.end());
        if (kept == dims)
            continue;
        // The truncated core is projected again from the input, which is cheaper
        // than keeping a copy of the full core around
        std::vector<MatrixXd> U(dims.size()), Ut(dims.size());
        for (size_t k = 0; k < dims.size(); ++k) {
            U[k] = Us[k].leftCols(kept[k]);
            Ut[k] = U[k].transpose();
        }
        std::vector<double> truncated = multi_mode_product(to_doubles(input, numel(dims)), dims, Ut);
        const double dropped = std::max(total - energy(truncated), 0.0);  // Exact, as the factors are orthonormal
        std::vector<uint8_t> bytes = encode_decomposition(std::move(truncated), kept, U, input, sse - dropped, verbose);
        if (verbose)
            std::cout << "Truncating singular vectors (" << fraction << " of the error budget): " << bytes.size()
                      << " instead of " << best.size() << " bytes\n";
        if (double(bytes.size()) > 1.005 * double(smallest))
            break;
        smallest = std::min(smallest, bytes.size());
        best = std::move(bytes);
    }
    return best;
}

// MSE of the decompressed tensor, estimated on (at least) 16 slices along the last mode
double sampled_mse(const std::vector<uint8_t>& compressed, const Tensor& input) {
    const size_t n = input.sizes.size(), last = input.sizes.back();
    const size_t step = std::max<size_t>(1, last / 16), slice = input.bytes.size() / dtype_size(input.type) / last;
    DecompressOptions opts;
    opts.cutout.resize(n);
    opts.cutout.back() = Slice("::" + std::to_string(step));
    const Tensor sample = decompress(compressed, opts);
    const size_t count = sample.bytes.size() / dtype_size(sample.type);
    double sse = 0;
    for (size_t i = 0; i < count; ++i) {
        const double d = value_at(sample, i) - value_at(input, (i / slice) * step * slice + i % slice);
        sse += d * d;
    }
    return sse / count;
}

}  // namespace

std::vector<uint8_t> compress(const Tensor& input, const CompressOptions& opts) {
    const Dims dims(input.sizes.begin(), input.sizes.end());
    const size_t n = dims.size(), size = numel(dims);
    if (n == 0 || n > 255)
        throw std::invalid_argument("tensors must have between 1 and 255 dimensions");
    if (input.bytes.size() != size * dtype_size(input.type))
        throw std::invalid_argument("data size does not match the tensor sizes and type");
    if (opts.verbose) {
        std::cout << "\n/***** Compression: " << n << "D tensor of size " << dims[0];
        for (size_t k = 1; k < n; ++k)
            std::cout << " x " << dims[k];
        std::cout << " *****/\n\n";
    }

    std::vector<double> data;
    double datamin = std::numeric_limits<double>::infinity(), datamax = -datamin, sumsq = 0;
    {
        Step step(opts.verbose, "Casting input data");
        data = to_doubles(input, size);
        for (double v : data) {
            if (!std::isfinite(v))
                throw std::invalid_argument("the input contains NaN or infinite values");
            datamin = std::min(datamin, v);
            datamax = std::max(datamax, v);
            sumsq += v * v;
        }
    }

    // Target mean squared error
    double mse;
    if (opts.target == Target::Eps)
        mse = opts.value * opts.value * sumsq / size;
    else if (opts.target == Target::RMSE)
        mse = opts.value * opts.value;
    else
        mse = std::pow((datamax - datamin) / (2 * std::pow(10, opts.value / 20)), 2);
    if (opts.verbose) {
        const double rmse = std::sqrt(mse);
        std::cout << "Input statistics: min = " << datamin << ", max = " << datamax << ", norm = " << std::sqrt(sumsq) << "\n"
                  << "We target eps = " << std::sqrt(mse * size / sumsq) << ", rmse = " << rmse
                  << ", psnr = " << 20 * std::log10((datamax - datamin) / (2 * rmse)) << "\n";
    }

    const bool integer = input.type == DType::UInt8 || input.type == DType::UInt16 || input.type == DType::Int32;
    double coding_mse = integer ? mse_before_rounding(mse) : mse;
    std::vector<uint8_t> result = encode_tensor(std::move(data), input, coding_mse * size, opts.verbose);

    // Where rounding matters most, the model above is only approximate: check
    // the actual error and, if the target was missed, code again more finely
    for (int attempt = 0; integer && coding_mse > 1e-3 && coding_mse < 4 && attempt < 2; ++attempt) {
        double actual;
        {
            Step step(opts.verbose, "Verifying error after rounding");
            actual = sampled_mse(result, input);
        }
        if (actual <= mse)
            break;
        coding_mse *= 0.98 * mse / actual;
        result = encode_tensor(to_doubles(input, size), input, coding_mse * size, opts.verbose);
    }
    return result;
}

}  // namespace tthresh
