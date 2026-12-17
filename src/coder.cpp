#include "coder.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tthresh {
namespace {

constexpr int kTopPlane = 62;                      // Bit plane of the largest magnitude
constexpr uint64_t kSign = uint64_t(1) << 63;      // Signs are kept in the otherwise unused top bit
constexpr uint64_t kMagnitude = kSign - 1;
constexpr int kExponentBias = 1100;                // ilogb() of a nonzero double lies in [-1074, 1023]
constexpr int kRunContexts = 24;
constexpr size_t kSumChunks = 256;                 // Fixed, so results don't depend on the thread count

struct Models {
    BitModel unary[kRunContexts][64];  // Run length class, by class of the previous run
    BitModel mantissa[64][2];          // Two leading bits below the run's top bit
    BitModel refine[4];                // Refinement bit, by planes since significance (1, 2, 3, 4+)
};

// Bits of `t` from plane p up
uint64_t mask_from(int p) { return kMagnitude & (~uint64_t(0) << p); }

template <class F>
double deterministic_sum(size_t n, F f) {
    double partial[kSumChunks] = {};
#pragma omp parallel for schedule(static)
    for (ptrdiff_t c = 0; c < ptrdiff_t(kSumChunks); ++c) {
        double s = 0;
        for (size_t i = n * c / kSumChunks, end = n * (c + 1) / kSumChunks; i < end; ++i)
            s += f(i);
        partial[c] = s;
    }
    double s = 0;
    for (double p : partial)
        s += p;
    return s;
}

// Variable-length unsigned integer as direct bits
template <class Enc>
void put_varint(Enc& enc, uint64_t v) {
    const int w = std::bit_width(v);
    enc.put(w, 7);
    enc.put(v, w);
}
uint64_t get_varint(Decoder& dec) {
    return dec.get(int(dec.get(7)));
}

int refine_context(uint64_t t, int q) { return std::min(std::bit_width(t & kMagnitude) - 1 - q, 4) - 1; }

// Run lengths: adaptive Exp-Golomb. The class (bit length) is coded in unary,
// in a context given by the previous run's class; its two leading mantissa bits are modeled.
template <class Enc>
void encode_run(Enc& enc, Models& m, uint64_t run, int& prev) {
    const int ctx = std::min(prev, kRunContexts - 1);
    prev = std::bit_width(run);
    const uint64_t v = run + 1;
    const int nb = std::bit_width(v) - 1;
    for (int j = 0; j < nb; ++j)
        enc.encode(m.unary[ctx][j], 1);
    if (nb < 63)
        enc.encode(m.unary[ctx][nb], 0);
    for (int j = nb - 1; j >= std::max(nb - 2, 0); --j)
        enc.encode(m.mantissa[nb][nb - 1 - j], (v >> j) & 1);
    if (nb > 2)
        enc.put(v & ((uint64_t(1) << (nb - 2)) - 1), nb - 2);
}

uint64_t decode_run(Decoder& dec, Models& m, int& prev) {
    const int ctx = std::min(prev, kRunContexts - 1);
    int nb = 0;
    while (nb < 63 && dec.decode(m.unary[ctx][nb]))
        ++nb;
    uint64_t v = 1;
    for (int j = nb - 1; j >= std::max(nb - 2, 0); --j)
        v = (v << 1) | dec.decode(m.mantissa[nb][nb - 1 - j]);
    if (nb > 2)
        v = (v << (nb - 2)) | dec.get(nb - 2);
    prev = std::bit_width(v - 1);
    return v - 1;
}

bool none_from(const uint64_t* Q, uint64_t mask) {  // No element of Q[0:8] has bits in mask
    return !((Q[0] | Q[1] | Q[2] | Q[3] | Q[4] | Q[5] | Q[6] | Q[7]) & mask);
}

// Codes bit plane q of Q[a:b]. Q holds magnitudes (bits 0-62) and signs (bit 63).
template <class Enc>
void encode_plane(Enc& enc, Models& m, const uint64_t* Q, size_t a, size_t b, int q) {
    const uint64_t above = mask_from(q + 1), here = mask_from(q);
    int prev = 0;
    for (size_t i = a; i < b;) {
        if (Q[i] & above) {  // Already significant: refinement bit
            enc.encode(m.refine[refine_context(Q[i], q)], (Q[i] >> q) & 1);
            ++i;
            continue;
        }
        // Count insignificant coefficients up to the next newly significant one, at j
        uint64_t run = 0;
        size_t j = i;
        while (j < b) {
            if (j + 8 <= b && none_from(Q + j, here)) {
                run += 8;
                j += 8;
            } else if (Q[j] & above) {
                ++j;
            } else if (Q[j] & here) {
                break;
            } else {
                ++run;
                ++j;
            }
        }
        encode_run(enc, m, run, prev);
        while (i < j) {  // Refinement bits of the significant coefficients inside the run
            if (i + 8 <= j && none_from(Q + i, above)) {
                i += 8;
                continue;
            }
            if (Q[i] & above)
                enc.encode(m.refine[refine_context(Q[i], q)], (Q[i] >> q) & 1);
            ++i;
        }
        if (j < b) {
            enc.put(Q[j] >> 63, 1);
            i = j + 1;
        }
    }
}

void decode_plane(Decoder& dec, Models& m, uint64_t* T, size_t a, size_t b, int q) {
    const uint64_t above = mask_from(q + 1), bit = uint64_t(1) << q;
    int prev = 0;
    for (size_t i = a; i < b;) {
        if (T[i] & above) {
            if (dec.decode(m.refine[refine_context(T[i], q)]))
                T[i] |= bit;
            ++i;
            continue;
        }
        uint64_t run = decode_run(dec, m, prev);
        while (i < b) {
            if (run >= 8 && i + 8 <= b && none_from(T + i, above)) {
                run -= 8;
                i += 8;
            } else if (T[i] & above) {
                if (dec.decode(m.refine[refine_context(T[i], q)]))
                    T[i] |= bit;
                ++i;
            } else if (run > 0) {
                --run;
                ++i;
            } else {
                break;
            }
        }
        if (i < b) {
            T[i] |= bit | (dec.get(1) << 63);
            ++i;
        }
    }
}

void quantize(const std::vector<double>& x, CorePlan& r) {
    double maxabs = 0;
    for (double v : x)
        maxabs = std::max(maxabs, std::fabs(v));
    if (maxabs == 0 || !std::isfinite(maxabs))
        return;
    r.exponent = std::ilogb(maxabs);
    if (std::abs(kTopPlane - r.exponent) > 480)  // Squared scales must stay within double range
        throw std::invalid_argument("data magnitudes must lie between about 1e-125 and 1e160");
    r.scale = std::ldexp(1.0, kTopPlane - r.exponent);
    r.Q.resize(x.size());
#pragma omp parallel for schedule(static)
    for (ptrdiff_t i = 0; i < ptrdiff_t(x.size()); ++i)
        r.Q[i] = uint64_t(std::fabs(x[i]) * r.scale) | (std::signbit(x[i]) ? kSign : 0);
}

// Squared error (in scaled units) of a coefficient coded down to plane p
struct PlaneError {
    uint64_t mask;
    double half;
    explicit PlaneError(int p) : mask(mask_from(p)), half(std::ldexp(0.5, p)) {}
    double operator()(double v, uint64_t Q) const {
        const uint64_t t = Q & mask;
        const double e = t ? v - double(t) - half : v;
        return e * e;
    }
};

// Decoder-side reconstruction: planes >= L were coded for the first `bp` coefficients, >= L+1 for the rest
void reconstruct(const uint64_t* T, size_t n, int exponent, int L, size_t bp, double* out) {
    const double inv_scale = std::ldexp(1.0, exponent - kTopPlane);
    const double half[2] = {std::ldexp(0.5, L), std::ldexp(0.5, L + 1)};
#pragma omp parallel for schedule(static)
    for (ptrdiff_t i = 0; i < ptrdiff_t(n); ++i) {
        const uint64_t t = T[i] & kMagnitude;
        const double v = t ? (double(t) + half[size_t(i) >= bp]) * inv_scale : 0.0;
        out[i] = (T[i] & kSign) ? -v : v;
    }
}

}  // namespace

bool CorePlan::significant(size_t i) const { return Q[i] & mask_from(i < bp ? L : L + 1); }

double CorePlan::step() const { return std::ldexp(1.0, L + exponent - kTopPlane); }

CorePlan plan_core(const std::vector<double>& x, double target_sse) {
    CorePlan plan;
    quantize(x, plan);
    replan_core(plan, x, target_sse);
    return plan;
}

double replan_core(CorePlan& plan, const std::vector<double>& x, double target_sse) {
    if (plan.empty())
        return 0;
    const size_t n = x.size();
    const double scale = plan.scale, target = target_sse * scale * scale;
    auto sse = [&](int p) {
        const PlaneError err(p);
        return deterministic_sum(n, [&](size_t i) { return err(std::fabs(x[i]) * scale, plan.Q[i]); });
    };
    const double s2 = scale * scale;
    plan.bp = n;
    if (const double s = sse(0); s > target) {  // Target is below the quantizer's resolution: code everything
        plan.L = 0;
        return s / s2;
    }
    // Coarsest plane L such that coding all of it meets the target...
    int lo = 0, hi = kTopPlane + 1;  // sse(lo) <= target < sse(hi)
    if (const double s = sse(hi); s <= target) {  // Not even the top plane is needed
        plan.L = hi;
        return s / s2;
    }
    double sse_hi = 0;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        const double s = sse(mid);
        if (s <= target)
            lo = mid;
        else
            hi = mid;
        if (s > target)
            sse_hi = s;
    }
    if (hi == kTopPlane + 1)
        sse_hi = sse(hi);
    plan.L = lo;
    // ...and then the first `bp` coefficients of plane L that are enough to meet it
    const PlaneError err_L(lo), err_above(lo + 1);
    auto delta = [&](size_t i) {
        const double v = std::fabs(x[i]) * scale;
        return err_L(v, plan.Q[i]) - err_above(v, plan.Q[i]);
    };
    double partial[kSumChunks];
#pragma omp parallel for schedule(static)
    for (ptrdiff_t c = 0; c < ptrdiff_t(kSumChunks); ++c) {
        double s = 0;
        for (size_t i = n * c / kSumChunks, end = n * (c + 1) / kSumChunks; i < end; ++i)
            s += delta(i);
        partial[c] = s;
    }
    double acc = sse_hi;
    size_t c = 0;
    while (c + 1 < kSumChunks && acc + partial[c] > target)
        acc += partial[c++];
    size_t bp = n * c / kSumChunks;
    for (const size_t end = n * (c + 1) / kSumChunks; bp < end && acc > target; ++bp)
        acc += delta(bp);
    if (bp == 0) {  // Plane L not needed after all
        plan.L = lo + 1;
        bp = n;
    }
    plan.bp = bp;
    return acc / s2;
}

void encode_core(Encoder& meta, std::vector<std::vector<uint8_t>>& segments, const CorePlan& plan,
                 std::vector<double>& x) {
    const size_t n = x.size();
    if (plan.empty() || plan.L > kTopPlane) {  // Nothing to code
        meta.put(1, 1);
        std::fill(x.begin(), x.end(), 0.0);
        return;
    }
    meta.put(0, 1);
    const int L = plan.L;
    const size_t bp = plan.bp;
    const std::vector<uint64_t>& Q = plan.Q;

    // Split into segments of similar work, to be coded in parallel. Work is
    // proportional to the number of coefficients plus (much more) significant ones.
    constexpr size_t kChunks = 4096;
    std::vector<size_t> work(kChunks);
    const uint64_t significant = mask_from(L);
#pragma omp parallel for schedule(static)
    for (ptrdiff_t c = 0; c < ptrdiff_t(kChunks); ++c) {
        size_t w = 0;
        for (size_t i = n * c / kChunks, end = n * (c + 1) / kChunks; i < end; ++i)
            w += 1 + ((Q[i] & significant) ? 32 : 0);
        work[c] = w;
    }
    size_t total_work = 0;
    for (size_t w : work)
        total_work += w;
    const size_t K = std::clamp<size_t>(total_work >> 23, 1, 64);
    std::vector<size_t> bounds = {0};
    for (size_t c = 0, acc = 0; c < kChunks; ++c) {
        acc += work[c];
        if (acc * K >= total_work * bounds.size() && bounds.size() < K)
            bounds.push_back(n * (c + 1) / kChunks);
    }
    while (bounds.size() < K)  // Only when all work was in the last chunk
        bounds.push_back(n);
    bounds.push_back(n);

    meta.put(plan.exponent + kExponentBias, 12);
    meta.put(L, 6);
    put_varint(meta, bp);
    meta.put(K, 7);
    for (size_t k = 1; k < K; ++k)
        put_varint(meta, bounds[k]);

    const size_t first = segments.size();
    segments.resize(first + K);
#pragma omp parallel for schedule(dynamic, 1)
    for (ptrdiff_t k = 0; k < ptrdiff_t(K); ++k) {
        Encoder enc;
        Models m;
        const size_t a = bounds[k], b = bounds[k + 1];
        for (int q = kTopPlane; q >= L; --q)
            encode_plane(enc, m, Q.data(), a, q == L ? std::clamp(bp, a, b) : b, q);
        segments[first + k] = enc.finish();
    }

    // Overwrite x with what the decoder will reconstruct
    std::vector<uint64_t> T(n);
#pragma omp parallel for schedule(static)
    for (ptrdiff_t i = 0; i < ptrdiff_t(n); ++i)
        T[i] = Q[i] & (mask_from(size_t(i) < bp ? L : L + 1) | kSign);
    reconstruct(T.data(), n, plan.exponent, L, bp, x.data());
}

std::vector<double> decode_core(Decoder& meta, const std::vector<std::vector<uint8_t>>& segments, size_t n) {
    std::vector<double> out(n, 0.0);
    if (meta.get(1))
        return out;
    const int exponent = int(meta.get(12)) - kExponentBias;
    const int L = int(meta.get(6));
    const size_t bp = get_varint(meta);
    const size_t K = meta.get(7);
    if (K == 0 || K > segments.size() || L > kTopPlane || bp > n)
        throw std::runtime_error("corrupt compressed stream");
    std::vector<size_t> bounds = {0};
    for (size_t k = 1; k < K; ++k)
        bounds.push_back(get_varint(meta));
    bounds.push_back(n);
    for (size_t k = 0; k < K; ++k)
        if (bounds[k] > bounds[k + 1])
            throw std::runtime_error("corrupt compressed stream");

    std::vector<uint64_t> T(n, 0);
#pragma omp parallel for schedule(dynamic, 1)
    for (ptrdiff_t k = 0; k < ptrdiff_t(K); ++k) {
        Decoder dec(segments[k].data(), segments[k].size());
        Models m;
        const size_t a = bounds[k], b = bounds[k + 1];
        for (int q = kTopPlane; q >= L; --q)
            decode_plane(dec, m, T.data(), a, q == L ? std::clamp(bp, a, b) : b, q);
    }
    reconstruct(T.data(), n, exponent, L, bp, out.data());
    return out;
}

// Factors: closed-loop DPCM down each column (singular vectors of smooth data
// are smooth), with a uniform quantizer and adaptively coded residuals. Each
// column uses whichever predictor codes it in the fewest bits.

namespace {

enum Predictor { kZero = 0, kPrevious = 1, kLinear = 2 };

struct FactorModels {
    BitModel predictor[2];
    BitModel zero[4];      // Residual is zero, by magnitude class of the previous residual
    BitModel unary[4][64]; // Bit length of |residual|
    BitModel mantissa[64]; // Leading bit below the top one
};

int residual_context(int64_t k) {
    const uint64_t a = k < 0 ? uint64_t(-k) : uint64_t(k);
    return a == 0 ? 0 : a == 1 ? 1 : a <= 3 ? 2 : 3;
}

// Prediction of entry i of a column from its reconstructed predecessors
double predict(int predictor, const double* rec, size_t i) {
    if (predictor == kZero || i == 0)
        return 0;
    if (predictor == kPrevious || i == 1)
        return rec[i - 1];
    return 2 * rec[i - 1] - rec[i - 2];
}

template <class Enc>
void encode_residual(Enc& enc, FactorModels& m, int64_t k, int ctx) {
    enc.encode(m.zero[ctx], k != 0);
    if (k == 0)
        return;
    enc.put(k < 0, 1);
    const uint64_t v = k < 0 ? uint64_t(-k) : uint64_t(k);
    const int nb = std::bit_width(v) - 1;
    for (int j = 0; j < nb; ++j)
        enc.encode(m.unary[ctx][j], 1);
    if (nb < 63)
        enc.encode(m.unary[ctx][nb], 0);
    if (nb >= 1)
        enc.encode(m.mantissa[nb], (v >> (nb - 1)) & 1);
    if (nb >= 2)
        enc.put(v & ((uint64_t(1) << (nb - 1)) - 1), nb - 1);
}

int64_t decode_residual(Decoder& dec, FactorModels& m, int ctx) {
    if (!dec.decode(m.zero[ctx]))
        return 0;
    const bool negative = dec.get(1);
    int nb = 0;
    while (nb < 63 && dec.decode(m.unary[ctx][nb]))
        ++nb;
    uint64_t v = 1;
    if (nb >= 1)
        v = (v << 1) | dec.decode(m.mantissa[nb]);
    if (nb >= 2)
        v = (v << (nb - 1)) | dec.get(nb - 1);
    return negative ? -int64_t(v) : int64_t(v);
}

template <class Enc>
void encode_column(Enc& enc, FactorModels& m, const double* x, size_t rows, double step, int predictor, double* rec) {
    enc.encode(m.predictor[0], predictor != kZero);
    if (predictor != kZero)
        enc.encode(m.predictor[1], predictor == kLinear);
    int ctx = 0;
    for (size_t i = 0; i < rows; ++i) {
        const double pred = predict(predictor, rec, i);
        const int64_t k = std::llround((x[i] - pred) / step);
        rec[i] = pred + double(k) * step;
        encode_residual(enc, m, k, ctx);
        ctx = residual_context(k);
    }
}

}  // namespace

double factor_error(const std::vector<double>& x, double step) {
    // Every predictor leaves errors uniform in [-step/2, step/2], except where
    // a value is quantized to zero; we estimate with no prediction.
    return deterministic_sum(x.size(), [&](size_t i) {
        const double e = x[i] - step * std::round(x[i] / step);
        return e * e;
    });
}

void encode_factor(Encoder& meta, const std::vector<double>& x, size_t rows, double step) {
    if (x.empty())
        return;
    meta.put_double(step);
    FactorModels m;
    std::vector<double> rec(rows);
    for (size_t j = 0; j < x.size() / rows; ++j) {
        const double* col = x.data() + j * rows;
        int best = kZero;
        double best_bits = std::numeric_limits<double>::infinity();
        for (int p : {kZero, kPrevious, kLinear}) {
            CostCounter dry;
            FactorModels copy = m;
            encode_column(dry, copy, col, rows, step, p, rec.data());
            if (dry.bits() < best_bits) {
                best_bits = dry.bits();
                best = p;
            }
        }
        encode_column(meta, m, col, rows, step, best, rec.data());
    }
}

std::vector<double> decode_factor(Decoder& meta, size_t rows, size_t cols) {
    std::vector<double> out(rows * cols);
    if (out.empty())
        return out;
    const double step = meta.get_double();
    if (!(step > 0) || !std::isfinite(step))
        throw std::runtime_error("corrupt compressed stream");
    FactorModels m;
    for (size_t j = 0; j < cols; ++j) {
        double* rec = out.data() + j * rows;
        int predictor = kZero;
        if (meta.decode(m.predictor[0]))
            predictor = meta.decode(m.predictor[1]) ? kLinear : kPrevious;
        int ctx = 0;
        for (size_t i = 0; i < rows; ++i) {
            const int64_t k = decode_residual(meta, m, ctx);
            rec[i] = predict(predictor, rec, i) + double(k) * step;
            ctx = residual_context(k);
        }
    }
    return out;
}

}  // namespace tthresh
