#include "coder.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace tthresh {
namespace {

constexpr int kTopPlane = 62;                      // Highest bit plane that magnitudes can use
constexpr uint64_t kSign = uint64_t(1) << 63;      // Signs are kept in the otherwise unused top bit
constexpr uint64_t kMagnitude = kSign - 1;
constexpr double kRound = 0.25;                    // Magnitudes are rounded up from this far below: a dead zone of 1.5 steps
constexpr int kRunContexts = 24;
constexpr size_t kSumChunks = 256;                 // Fixed, so results don't depend on the thread count

struct Models {
    BitModel unary[kRunContexts][64];  // Run length class, by class of the previous run
    BitModel mantissa[64][2];          // Two leading bits below the run's top bit
    BitModel refine[4][4];             // Refinement bit, by planes since significance (1, 2, 3, 4+) and neighbors
    BitModel near[16][4];              // Significance of coefficients with significant neighbors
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

// Significance of the neighbors of coefficients [a, b): for each one, how many of
// its (up to) 2N neighbors were significant before the current plane
class Neighborhood {
public:
    Neighborhood(size_t a, size_t b, const std::vector<size_t>& dims) : a_(a), b_(b), count_(b - a, 0) {
        size_t stride = 1;
        for (size_t d : dims) {
            if (d > 1)
                strides_.push_back(stride);
            stride *= d;
        }
        row_ = strides_.size() > 1 ? strides_[1] : 1;
    }
    int count(size_t i) const { return count_[i - a_]; }
    bool none8(size_t i) const {
        uint64_t w;
        std::memcpy(&w, &count_[i - a_], 8);
        return !w;
    }
    void add(size_t i) { fresh_.push_back(i); }
    void end_plane() {
        for (size_t i : fresh_)
            for (size_t s : strides_) {
                if (i >= a_ + s)
                    bump(i - s);
                if (i + s < b_)
                    bump(i + s);
            }
        fresh_.clear();
    }
    // Context of a coefficient with count > 0: count, and whether its previous
    // neighbors along the first two modes are significant by now
    BitModel& near(Models& m, const uint64_t* T, size_t i, uint64_t mask) const {
        const int west = i > a_ && (T[i - 1] & mask), south = i >= a_ + row_ && (T[i - row_] & mask);
        return m.near[std::min(count(i), 15)][west + 2 * south];
    }
    BitModel& refine(Models& m, uint64_t t, size_t i, int q) const {
        return m.refine[refine_context(t, q)][std::min((count(i) + 1) / 2, 3)];
    }

private:
    void bump(size_t i) { uint8_t& c = count_[i - a_]; c += c < 255; }
    size_t a_, b_, row_;
    std::vector<size_t> strides_, fresh_;
    std::vector<uint8_t> count_;
};

bool none_from(const uint64_t* Q, uint64_t mask) {  // No element of Q[0:8] has bits in mask
    return !((Q[0] | Q[1] | Q[2] | Q[3] | Q[4] | Q[5] | Q[6] | Q[7]) & mask);
}

// Codes bit plane q of Q[a:b]. Q holds magnitudes (bits 0-62) and signs (bit 63).
template <class Enc>
void encode_plane(Enc& enc, Models& m, Neighborhood& nb, const uint64_t* Q, size_t a, size_t b, int q) {
    const uint64_t above = mask_from(q + 1), here = mask_from(q);
    int prev = 0;
    // Codes coefficient i if it does not belong to a run
    auto single = [&](size_t i) {
        if (Q[i] & above) {
            enc.encode(nb.refine(m, Q[i], i, q), (Q[i] >> q) & 1);
        } else if (nb.count(i)) {
            const bool bit = Q[i] & here;
            enc.encode(nb.near(m, Q, i, here), bit);
            if (bit) {
                enc.put(Q[i] >> 63, 1);
                nb.add(i);
            }
        } else {
            return false;
        }
        return true;
    };
    for (size_t i = a; i < b;) {
        if (single(i)) {
            ++i;
            continue;
        }
        // Count isolated insignificant coefficients up to the next newly significant one, at j
        uint64_t run = 0;
        size_t j = i;
        while (j < b) {
            if (j + 8 <= b && nb.none8(j) && none_from(Q + j, here)) {
                run += 8;
                j += 8;
            } else if ((Q[j] & above) || nb.count(j)) {
                ++j;
            } else if (Q[j] & here) {
                break;
            } else {
                ++run;
                ++j;
            }
        }
        encode_run(enc, m, run, prev);
        while (i < j) {  // The other coefficients inside the run
            if (i + 8 <= j && nb.none8(i) && none_from(Q + i, above)) {
                i += 8;
                continue;
            }
            single(i);
            ++i;
        }
        if (j < b) {
            enc.put(Q[j] >> 63, 1);
            nb.add(j);
            i = j + 1;
        }
    }
    nb.end_plane();
}

void decode_plane(Decoder& dec, Models& m, Neighborhood& nb, uint64_t* T, size_t a, size_t b, int q) {
    const uint64_t above = mask_from(q + 1), here = mask_from(q), bit = uint64_t(1) << q;
    int prev = 0;
    auto single = [&](size_t i) {
        if (T[i] & above) {
            if (dec.decode(nb.refine(m, T[i], i, q)))
                T[i] |= bit;
        } else if (nb.count(i)) {
            if (dec.decode(nb.near(m, T, i, here))) {
                T[i] |= bit | (dec.get(1) << 63);
                nb.add(i);
            }
        } else {
            return false;
        }
        return true;
    };
    for (size_t i = a; i < b;) {
        if (single(i)) {
            ++i;
            continue;
        }
        uint64_t run = decode_run(dec, m, prev);
        while (i < b) {
            if (run >= 8 && i + 8 <= b && nb.none8(i) && none_from(T + i, above)) {
                run -= 8;
                i += 8;
            } else if (single(i)) {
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
            nb.add(i);
            ++i;
        }
    }
    nb.end_plane();
}

// Reconstruction classes of a nonzero magnitude: 1, 2-3, 4+
int offset_class(uint64_t t) { return std::min(std::bit_width(t), kOffsets) - 1; }

uint64_t quantize(double v, double inv_step) { return uint64_t(v * inv_step + kRound); }

// Quantizes x with a step, finds the reconstruction offsets that minimize the squared error, and returns it
double quantize_all(const std::vector<double>& x, double step, CorePlan& plan) {
    using Sums = std::array<double, 3 * kOffsets + 1>;  // Count, sum, and sum of squares of remainders; energy of zeros
    const size_t n = x.size();
    const double inv = 1 / step;
    plan.step = step;
    plan.Q.resize(n);
    std::vector<Sums> partial(kSumChunks);
#pragma omp parallel for schedule(static)
    for (ptrdiff_t c = 0; c < ptrdiff_t(kSumChunks); ++c) {
        Sums s{};
        for (size_t i = n * c / kSumChunks, end = n * (c + 1) / kSumChunks; i < end; ++i) {
            const double v = std::fabs(x[i]);
            const uint64_t t = quantize(v, inv);
            plan.Q[i] = t | (std::signbit(x[i]) ? kSign : 0);
            if (t == 0) {
                s[3 * kOffsets] += v * v;
                continue;
            }
            const int k = 3 * offset_class(t);
            const double e = v * inv - double(t) + kRound;  // In [0, 1)
            s[k] += 1;
            s[k + 1] += e;
            s[k + 2] += e * e;
        }
        partial[c] = s;
    }
    Sums s{};
    for (const Sums& q : partial)
        for (size_t k = 0; k < s.size(); ++k)
            s[k] += q[k];
    double sse = 0;
    for (int k = 0; k < kOffsets; ++k) {
        const double count = s[3 * k], sum = s[3 * k + 1], squares = s[3 * k + 2];
        plan.offsets[k] = count > 0 ? uint8_t(std::clamp(256 * sum / count, 0.0, 255.0)) : 128;
        const double o = (plan.offsets[k] + 0.5) / 256;
        sse += squares - 2 * o * sum + count * o * o;
    }
    return sse * step * step + s[3 * kOffsets];
}

// Decoder-side reconstruction
void reconstruct(const uint64_t* T, size_t n, double step, const Offsets& offsets, double* out) {
    double offset[kOffsets];
    for (int k = 0; k < kOffsets; ++k)
        offset[k] = (offsets[k] + 0.5) / 256 - kRound;
#pragma omp parallel for schedule(static)
    for (ptrdiff_t i = 0; i < ptrdiff_t(n); ++i) {
        const uint64_t t = T[i] & kMagnitude;
        const double v = t ? (double(t) + offset[offset_class(t)]) * step : 0.0;
        out[i] = (T[i] & kSign) ? -v : v;
    }
}

}  // namespace

CorePlan plan_core(const std::vector<double>& x, double target_sse,
                   const std::function<double(const CorePlan&)>& other_error) {
    const size_t n = x.size();
    CorePlan plan;
    double maxabs = 0;
    for (double v : x)
        maxabs = std::max(maxabs, std::fabs(v));
    if (maxabs == 0 || !std::isfinite(maxabs))
        return plan;
    if (maxabs < 1e-125 || maxabs > 1e160)  // Squares must stay within double range
        throw std::invalid_argument("data magnitudes must lie between about 1e-125 and 1e160");
    const double energy = deterministic_sum(n, [&](size_t i) { return x[i] * x[i]; });
    if (energy <= target_sse)
        return plan;

    auto error = [&](double step) {
        const double e = quantize_all(x, step, plan);
        return other_error ? e + other_error(plan) : e;
    };
    // Search for the largest step that meets the target, on a log-log scale (where
    // the error is close to linear), between two bounds that are tightened until
    // the error is within 0.1% of the target. Magnitudes get 52 bits at most.
    const double finest = std::ldexp(maxabs, -52), coarsest = maxabs / (1 - kRound);
    double lo = finest, hi = coarsest, e_lo = -1, e_hi = -1;  // Errors are negative until evaluated
    double step = std::clamp(std::sqrt(4 * target_sse / double(n)), lo, hi);
    for (int iter = 0; iter < 40; ++iter) {
        const double e = error(step);
        if (e <= target_sse) {
            lo = step, e_lo = e;
            if (e >= 0.999 * target_sse || step == coarsest)
                break;
        } else {
            hi = step, e_hi = e;
            if (step == finest)  // The target is below the resolution of doubles
                return plan;
        }
        if (e_lo >= 0 && hi / lo < 1 + 1e-5)
            break;
        if (e_lo < 0)  // Errors grow about as step^p, with p <= 2 (and lower at low rates)
            step = std::max(finest, step * std::min(0.95, std::pow(target_sse / e, 0.7)));
        else if (e_hi < 0)
            step = std::min(coarsest, step * std::max(1.05, std::pow(target_sse / std::max(e, 1e-6 * target_sse), 0.6)));
        else {
            const double t = std::log(0.9995 * target_sse / e_lo) / std::log(e_hi / e_lo);
            step = lo * std::pow(hi / lo, iter % 4 == 3 || !std::isfinite(t) ? 0.5 : std::clamp(t, 0.02, 0.98));
        }
    }
    if (plan.step != lo)
        quantize_all(x, lo, plan);
    return plan;
}

void encode_core(Encoder& meta, std::vector<std::vector<uint8_t>>& segments, const CorePlan& plan,
                 std::vector<double>& x, const std::vector<size_t>& dims) {
    const size_t n = x.size();
    if (plan.empty()) {  // Nothing to code
        meta.put(1, 1);
        std::fill(x.begin(), x.end(), 0.0);
        return;
    }
    meta.put(0, 1);
    const std::vector<uint64_t>& Q = plan.Q;
    uint64_t all = 0;
#pragma omp parallel for schedule(static) reduction(| : all)
    for (ptrdiff_t i = 0; i < ptrdiff_t(n); ++i)
        all |= Q[i];
    const int top = std::bit_width(all & kMagnitude) - 1;  // Highest nonempty plane, or -1

    // Split into segments of similar work, to be coded in parallel. Work is
    // proportional to the number of coefficients plus (much more) significant ones.
    constexpr size_t kChunks = 4096;
    std::vector<size_t> work(kChunks);
#pragma omp parallel for schedule(static)
    for (ptrdiff_t c = 0; c < ptrdiff_t(kChunks); ++c) {
        size_t w = 0;
        for (size_t i = n * c / kChunks, end = n * (c + 1) / kChunks; i < end; ++i)
            w += 1 + ((Q[i] & kMagnitude) ? 32 : 0);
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

    meta.put_double(plan.step);
    for (uint8_t o : plan.offsets)
        meta.put(o, 8);
    meta.put(top + 1, 6);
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
        Neighborhood nb(a, b, dims);
        for (int q = top; q >= 0; --q)
            encode_plane(enc, m, nb, Q.data(), a, b, q);
        segments[first + k] = enc.finish();
    }

    // Overwrite x with what the decoder will reconstruct
    reconstruct(Q.data(), n, plan.step, plan.offsets, x.data());
}

std::vector<double> decode_core(Decoder& meta, const std::vector<std::vector<uint8_t>>& segments, const std::vector<size_t>& dims) {
    size_t n = 1;
    for (size_t d : dims)
        n *= d;
    std::vector<double> out(n, 0.0);
    if (meta.get(1))
        return out;
    const double step = meta.get_double();
    Offsets offsets;
    for (uint8_t& o : offsets)
        o = uint8_t(meta.get(8));
    const int top = int(meta.get(6)) - 1;
    const size_t K = meta.get(7);
    if (K == 0 || K > segments.size() || !(step > 0) || !std::isfinite(step))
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
        Neighborhood nb(a, b, dims);
        for (int q = top; q >= 0; --q)
            decode_plane(dec, m, nb, T.data(), a, b, q);
    }
    reconstruct(T.data(), n, step, offsets, out.data());
    return out;
}

// Factors: closed-loop DPCM down each column (singular vectors of smooth data
// are smooth), with a uniform quantizer and adaptively coded residuals. Each
// column uses whichever predictor gives the best rate-distortion tradeoff.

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

// Returns the squared error, in steps
template <class Enc>
double encode_column(Enc& enc, FactorModels& m, const double* x, size_t rows, double step, int predictor, double* rec) {
    enc.encode(m.predictor[0], predictor != kZero);
    if (predictor != kZero)
        enc.encode(m.predictor[1], predictor == kLinear);
    int ctx = 0;
    double sse = 0;
    for (size_t i = 0; i < rows; ++i) {
        const double pred = predict(predictor, rec, i);
        const int64_t k = std::llround((x[i] - pred) / step);
        rec[i] = pred + double(k) * step;
        sse += (x[i] - rec[i]) * (x[i] - rec[i]);
        encode_residual(enc, m, k, ctx);
        ctx = residual_context(k);
    }
    return sse / (step * step);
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
        double best_cost = std::numeric_limits<double>::infinity();
        for (int p : {kZero, kPrevious, kLinear}) {
            CostCounter dry;
            FactorModels copy = m;
            const double sse = encode_column(dry, copy, col, rows, step, p, rec.data());
            // At high rates, 1 bit less per value makes the error step^2 / 12 four times as large
            const double cost = dry.bits() + 6 / std::numbers::ln2 * sse;
            if (cost < best_cost) {
                best_cost = cost;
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
