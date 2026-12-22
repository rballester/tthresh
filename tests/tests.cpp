// Unit tests (no framework needed: each check prints on failure)
#include "bitstream.hpp"
#include "coder.hpp"
#include "tthresh.hpp"
#include "tucker.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <iostream>
#include <random>

using namespace tthresh;

static int failures = 0;
#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK(" #cond ") failed\n"; \
            ++failures;                                                               \
        }                                                                             \
    } while (0)

static void test_range_coder() {
    std::mt19937_64 rng(1);
    std::vector<int> bits(100000);
    std::vector<uint64_t> raw(1000);
    for (auto& b : bits)
        b = rng() % 10 < 2;  // Skewed, so the models have something to learn
    for (auto& r : raw)
        r = rng();
    Encoder enc;
    BitModel m[3];
    for (size_t i = 0; i < bits.size(); ++i) {
        enc.encode(m[i % 3], bits[i]);
        if (i % 100 == 0)
            enc.put(raw[i / 100], int(1 + i / 100 % 64));
    }
    const auto bytes = enc.finish();
    CHECK(bytes.size() < (0.75 * bits.size() + 33 * raw.size()) / 8);  // Skewed bits cost < 0.75 bits each
    Decoder dec(bytes.data(), bytes.size());
    BitModel d[3];
    bool ok = true;
    for (size_t i = 0; i < bits.size(); ++i) {
        ok &= dec.decode(d[i % 3]) == bits[i];
        if (i % 100 == 0) {
            const int n = int(1 + i / 100 % 64);
            ok &= dec.get(n) == (n == 64 ? raw[i / 100] : raw[i / 100] & ((uint64_t(1) << n) - 1));
        }
    }
    CHECK(ok);
}

static std::vector<double> random_tensor(const Dims& dims, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> g;
    std::vector<double> x(numel(dims));
    for (auto& v : x)
        v = g(rng);
    return x;
}

static void test_hosvd() {
    const Dims dims = {7, 5, 6, 4};
    const auto x = random_tensor(dims, 2);
    auto core = x;
    const auto Us = hosvd(core, dims);
    for (size_t k = 0; k < dims.size(); ++k)  // Orthogonal factors
        CHECK((Us[k].transpose() * Us[k] - MatrixXd::Identity(dims[k], dims[k])).norm() < 1e-10);
    const auto y = multi_mode_product(core, dims, Us);
    double err = 0, norm = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        err += (x[i] - y[i]) * (x[i] - y[i]);
        norm += x[i] * x[i];
    }
    CHECK(std::sqrt(err / norm) < 1e-12);
}

static void test_core_coder() {
    const Dims dims = {50, 40, 25};
    const size_t n = 50000;
    std::mt19937_64 rng(3);
    std::exponential_distribution<double> e(1.0);
    std::vector<double> x(n);
    for (size_t i = 0; i < n; ++i)  // Decaying magnitudes, like a Tucker core
        x[i] = (rng() % 2 ? 1 : -1) * e(rng) * std::exp(-double(i) / 5000);
    x[123] = 0;
    for (double target : {1e-1, 1e-4, 1e-8}) {
        auto y = x;
        Encoder meta;
        std::vector<std::vector<uint8_t>> segments;
        encode_core(meta, segments, plan_core(y, target), y, dims);
        double sse = 0;
        for (size_t i = 0; i < n; ++i)
            sse += (x[i] - y[i]) * (x[i] - y[i]);
        CHECK(sse <= target);
        CHECK(sse >= 0.99 * target);  // The step is not finer than needed
        const auto bytes = meta.finish();
        Decoder dec(bytes.data(), bytes.size());
        const auto z = decode_core(dec, segments, dims);
        CHECK(z == y);  // The encoder knows exactly what the decoder will reconstruct
    }
}

static void test_factor_coder() {
    const size_t rows = 60, cols = 5;
    auto x = random_tensor({rows * cols}, 4);
    for (size_t i = 1; i < rows; ++i)  // Make the first column smooth, so that prediction pays off
        x[i] = x[i - 1] + 0.01 * x[i];
    for (double step : {1e-6, 1e-2, 1.0}) {
        Encoder meta;
        encode_factor(meta, x, rows, step);
        const auto bytes = meta.finish();
        Decoder dec(bytes.data(), bytes.size());
        const auto y = decode_factor(dec, rows, cols);
        double sse = 0, max_err = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            sse += (x[i] - y[i]) * (x[i] - y[i]);
            max_err = std::max(max_err, std::fabs(x[i] - y[i]));
        }
        CHECK(max_err <= step / 2 * (1 + 1e-9));
        CHECK(sse <= 2 * factor_error(x, step) + 1e-30);
    }
}

static Tensor smooth_tensor(DType type) {
    Tensor t;
    t.sizes = {20, 16, 12};
    t.type = type;
    const size_t n = 20 * 16 * 12;
    t.bytes.resize(n * 4);
    for (size_t i = 0; i < n; ++i) {
        const double x = i % 20, y = (i / 20) % 16, z = double(i / 320);
        const float v = float(100 * std::sin(x / 5) * std::cos(y / 4) + z * z / 2 + 120);
        std::memcpy(t.bytes.data() + 4 * i, &v, 4);
    }
    return t;
}

static void test_end_to_end() {
    const Tensor t = smooth_tensor(DType::Float32);
    for (double psnr : {30.0, 50.0, 80.0}) {
        const auto c = compress(t, {Target::PSNR, psnr, false});
        const Tensor r = decompress(c, {});
        CHECK(r.sizes == t.sizes);
        const ErrorStats s = compare(t, r);
        CHECK(s.psnr >= psnr - 0.5);  // Factor quantization may cost a little
        std::cout << "target " << psnr << " got " << s.psnr << " bytes " << c.size() << "\n";
    }
    // Cutouts: every second slice along x equals the full reconstruction, subsampled
    const auto c = compress(t, {Target::PSNR, 50, false});
    const Tensor full = decompress(c, {});
    DecompressOptions opts;
    opts.cutout = {Slice("::2"), Slice(":"), Slice("3")};
    const Tensor part = decompress(c, opts);
    CHECK((part.sizes == std::vector<uint32_t>{10, 16, 1}));
    bool same = true;
    for (size_t y = 0; y < 16; ++y)
        for (size_t x = 0; x < 10; ++x) {
            float a, b;
            std::memcpy(&a, part.bytes.data() + 4 * (y * 10 + x), 4);
            std::memcpy(&b, full.bytes.data() + 4 * (3 * 320 + y * 20 + 2 * x), 4);
            same &= std::fabs(a - b) < 1e-3;
        }
    CHECK(same);
    // All-zero input
    Tensor zeros = t;
    std::fill(zeros.bytes.begin(), zeros.bytes.end(), 0);
    const Tensor rz = decompress(compress(zeros, {Target::PSNR, 40, false}), {});
    CHECK(rz.bytes == zeros.bytes);
}

static std::vector<uint8_t> read_file(const std::string& name) {
    std::ifstream f(name, std::ios::binary);
    CHECK(bool(f));
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// Files compressed by an earlier build must decode (on any platform) to what
// that build decoded. Regenerate them only when kFormatVersion changes.
static void test_golden(const std::string& dir) {
    for (const char* name : {"smooth_float_p25", "smooth_float_p45", "sphere32_uchar_p35"}) {
        const Tensor r = decompress(read_file(dir + "/" + name + ".tth"), {});
        const std::vector<uint8_t> expected = read_file(dir + "/" + name + ".expected");
        CHECK(r.bytes.size() == expected.size());
        if (r.bytes.size() != expected.size())
            continue;
        if (r.type == DType::Float32) {
            std::vector<float> a(r.bytes.size() / 4), b(a.size());
            std::memcpy(a.data(), r.bytes.data(), r.bytes.size());
            std::memcpy(b.data(), expected.data(), expected.size());
            double max_diff = 0;
            for (size_t i = 0; i < a.size(); ++i)
                max_diff = std::max(max_diff, double(std::fabs(a[i] - b[i])));
            CHECK(max_diff < 1e-5);  // The data range is about 3
        } else {  // Rounding may flip a value that sits right at .5
            size_t off = 0;
            for (size_t i = 0; i < expected.size(); ++i) {
                CHECK(std::abs(int(r.bytes[i]) - int(expected[i])) <= 1);
                off += r.bytes[i] != expected[i];
            }
            CHECK(off * 1000 <= expected.size());
        }
    }
}

int main(int argc, char* argv[]) {
    test_range_coder();
    test_hosvd();
    test_core_coder();
    test_factor_coder();
    test_end_to_end();
    if (argc > 1)
        test_golden(argv[1]);
    if (failures)
        std::cerr << failures << " check(s) failed\n";
    else
        std::cout << "All tests passed\n";
    return failures ? 1 : 0;
}
