// Fuzzing of the decompressor: corrupt or hostile input must raise an
// exception, never crash. Build with -DTTHRESH_FUZZ=ON (adds sanitizers).
//
// With libFuzzer (Clang with -fsanitize=fuzzer) this is a regular fuzz target.
// Otherwise it is a small standalone mutational fuzzer:
//     fuzz_decompress <iterations> <seed files...>
#include "tthresh.hpp"

#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <new>
#include <random>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    // A tiny file may legitimately describe a huge tensor (e.g. all zeros);
    // skip those so that the fuzzer looks for bugs, not for out-of-memory
    if (size >= 6) {
        const size_t n = data[5];
        double numel = 1;
        for (size_t k = 0; k < n && 6 + 4 * k + 4 <= size; ++k) {
            uint32_t s;
            std::memcpy(&s, data + 6 + 4 * k, 4);
            numel *= s;
        }
        if (numel > 1e7)
            return 0;
    }
    try {
        tthresh::decompress(std::vector<uint8_t>(data, data + size), {});
    } catch (const std::exception&) {  // Includes std::bad_alloc from absurd sizes
    }
    return 0;
}

#ifndef TTHRESH_LIBFUZZER
int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "usage: fuzz_decompress <iterations> <seed files...>\n";
        return 2;
    }
    std::vector<std::vector<uint8_t>> seeds;
    for (int i = 2; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary);
        seeds.emplace_back(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    const long iterations = std::atol(argv[1]);
    std::mt19937_64 rng(12345);
    auto pick = [&](size_t n) { return n ? size_t(rng() % n) : 0; };
    for (long it = 0; it < iterations; ++it) {
        std::vector<uint8_t> d = seeds[pick(seeds.size())];
        const int edits = 1 + int(pick(8));
        for (int e = 0; e < edits && !d.empty(); ++e) {
            const size_t pos = rng() % 4 ? pick(std::min<size_t>(d.size(), 64)) : pick(d.size());  // Headers often
            switch (pick(6)) {
            case 0: d[pos] ^= uint8_t(1u << pick(8)); break;
            case 1: d[pos] = uint8_t(rng()); break;
            case 2: d[pos] = std::vector<uint8_t>{0, 1, 0x7f, 0x80, 0xff}[pick(5)]; break;
            case 3: d.resize(pick(d.size())); break;
            case 4: d.insert(d.begin() + pos, uint8_t(rng())); break;
            case 5: d.erase(d.begin() + pos); break;
            }
        }
        LLVMFuzzerTestOneInput(d.data(), d.size());
        if ((it + 1) % 500 == 0)
            std::cout << it + 1 << " inputs\n" << std::flush;
    }
    std::cout << "No crashes in " << iterations << " inputs\n";
    return 0;
}
#endif
