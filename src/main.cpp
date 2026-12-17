// Command-line interface of tthresh
#include "tthresh.hpp"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <string>
#include <vector>

using namespace tthresh;

namespace {

void print_usage() {
    std::cout << R"(
tthresh )" << version << R"(: a multidimensional data compressor

Usage: tthresh <options>

	-h                        - Print this usage information and exit
	--version                 - Print the version and exit
	-i <input file>           - Input dataset in raw format. Either -i or -o (or both) must be specified
	-c <compressed file>      - Name for the compressed result
	-o [cutout] <output file> - If given, the compressed file (-c) will be decompressed to this file name
	                            	If [cutout] is given, a downsampled tensor will be reconstructed.
	                            	This is specified as in NumPy's slicing notation: start:stop:step
	                            	Use the separator ':' for downsampling; '/' for box filter decimation; 'l' for separable Lanczos-2
	-v                        - Verbose mode; prints main algorithm steps
	-d                        - Same as -v (kept for compatibility)

Compression parameters (needed with -i):

	-t <type>                 - Input type (can be "uchar", "ushort", "int", "float" or "double")
	-s <x> <y> <z> [...]      - Data sizes (3 or more integers); assumed to be in FORTRAN order (first dimension varies fastest)
	-e | -r | -p <target>     - Target accuracy (real); relative error, RMSE or PSNR, respectively

Optional compression parameters:

	-k <n>                    - Skip n leading bytes, for e.g. removing a header

Optional decompression parameters:

	-a                        - Autocrop: restrict reconstruction to its bounding box (resulting sizes will be printed)

Examples:

	tthresh -i data -t uchar -s 256^3 -p 40 -c data.tthresh -o data.decompressed - Compress and decompress a volume of unsigned chars with PSNR = 40
	tthresh -i data -k 16 -t float -s 128 256 64 100 -p 40 -c data.tthresh       - Compress a 4D tensor (e.g. time-dependent volume), skipping the first 16 bytes (header)
	tthresh -i data -t double -s 2^20 -p 40 -c data.tthresh                      - Compress a 1D signal with ~1M points by reshaping it into a 2^20 tensor
	tthresh -c data.tthresh -o ::2 ::2 ::2 data.decompressed                     - Decompress only the even tensor indices (final size: x8 smaller)
	tthresh -c data.tthresh -o :: :: 0 data.decompressed                         - Decompress the first z-slice
	tthresh -c data.tthresh -o ll4 ::-1 ::-1 data.decompressed                   - Lanczos downsample (x4) along the x-axis, invert the data along the other two axes

)";
}

[[noreturn]] void usage_error(const std::string& msg) {
    std::cout << "\nError: " << msg << "\nRun \"tthresh -h\" for usage information\n\n";
    std::exit(1);
}

bool is_flag(const std::string& arg) { return arg.size() >= 2 && arg[0] == '-' && std::isalpha(uint8_t(arg[1])); }

bool is_number(const std::string& s) {
    return !s.empty() && s.find_first_not_of("0123456789.") == std::string::npos;
}

double to_number(const std::string& s) {
    if (!is_number(s))
        usage_error("Numeric argument expected");
    return std::stod(s);
}

// "256" or "256^3" (a size repeated 3 times)
void parse_sizes(const std::string& arg, std::vector<uint32_t>& sizes) {
    const size_t caret = arg.find('^');
    const std::string base = arg.substr(0, caret), exponent = caret == std::string::npos ? "1" : arg.substr(caret + 1);
    if (base.find_first_not_of("0123456789") != std::string::npos || base.empty() ||
        exponent.find_first_not_of("0123456789") != std::string::npos || exponent.empty() ||
        std::stoull(base) == 0 || std::stoull(base) > UINT32_MAX || std::stoi(exponent) <= 0)
        usage_error("Unrecognized sizes: must be positive integers");
    sizes.insert(sizes.end(), std::stoi(exponent), uint32_t(std::stoull(base)));
}

std::vector<uint8_t> read_file(const std::string& name, size_t skip = 0) {
    std::ifstream f(name, std::ios::binary | std::ios::ate);
    if (!f)
        throw std::runtime_error("could not open \"" + name + "\"");
    const size_t size = size_t(f.tellg());
    if (skip > size)
        throw std::runtime_error("\"" + name + "\" is shorter than the bytes to skip");
    std::vector<uint8_t> bytes(size - skip);
    f.seekg(std::streamoff(skip));
    f.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size()));
    return bytes;
}

void write_file(const std::string& name, const std::vector<uint8_t>& bytes) {
    std::ofstream f(name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    if (!f)
        throw std::runtime_error("could not write \"" + name + "\"");
}

struct Args {
    std::optional<std::string> input, compressed, type;
    std::vector<std::string> output;  // Cutout slicings followed by the output file
    std::vector<uint32_t> sizes;
    std::optional<std::pair<Target, double>> target;
    std::optional<size_t> skip;
    bool autocrop = false, verbose = false, output_flag = false;
};

Args parse(int argc, char* argv[]) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (!is_flag(flag))
            usage_error("Unrecognized flag \"" + flag + "\"");
        if (flag.size() != 2)
            usage_error("Flags must have exactly 1 letter");
        std::vector<std::string> values;  // Everything up to the next flag
        while (i + 1 < argc && !is_flag(argv[i + 1]))
            values.push_back(argv[++i]);
        auto single = [&](auto& field, const std::string& what) {
            if (field)
                usage_error("Flag " + flag + " already set");
            if (values.size() != 1)
                usage_error("Flag " + flag + " expects " + what);
        };
        switch (flag[1]) {
        case 'h':
            print_usage();
            std::exit(0);
        case 'i': single(a.input, "a file name"); a.input = values[0]; break;
        case 'c': single(a.compressed, "a file name"); a.compressed = values[0]; break;
        case 't': single(a.type, "a type"); a.type = values[0]; break;
        case 'k': single(a.skip, "a number"); a.skip = size_t(to_number(values[0])); break;
        case 'e':
        case 'r':
        case 'p': {
            single(a.target, "a number");
            const Target t = flag[1] == 'e' ? Target::Eps : flag[1] == 'r' ? Target::RMSE : Target::PSNR;
            a.target = std::pair{t, to_number(values[0])};
            break;
        }
        case 's':
            if (!a.sizes.empty())
                usage_error("The sizes (-s) were already set");
            for (const auto& v : values)
                parse_sizes(v, a.sizes);
            break;
        case 'o':
            if (a.output_flag)
                usage_error("Flag -o already set");
            if (values.empty())
                usage_error("Specify a valid output file name");
            a.output_flag = true;
            a.output = values;
            break;
        case 'a': a.autocrop = true; break;
        case 'v':
        case 'd': a.verbose = true; break;
        default: usage_error("Unrecognized flag \"" + flag + "\"");
        }
        if ((flag[1] == 'a' || flag[1] == 'v' || flag[1] == 'd') && !values.empty())
            usage_error("Flag " + flag + " takes no arguments");
    }

    if (a.input) {
        if (!a.type)
            usage_error("Specify an I/O type (-t)");
        if (a.sizes.empty() || !a.target)
            usage_error("Specify both data sizes (-s) and accuracy target (-e, -r, or -p)");
        if (a.sizes.size() < 3)
            usage_error("Specify 3 or more integer sizes after -s (C memory order)");
    } else if (a.skip) {
        usage_error("Flag -k needs -i");
    } else if (a.type || !a.sizes.empty() || a.target) {
        usage_error("Decompression mode only accepts flags -c, -o, -v, -d, and -a");
    }
    if (!a.compressed)
        usage_error("Specify a file name for the compressed data set (-c)");
    if (a.autocrop && !a.output_flag)
        usage_error("Flag -a needs -o");
    if (a.autocrop && a.output.size() > 1)
        usage_error("A cutout subtensor cannot be specified if -a is set");
    if (!a.input && !a.output_flag)
        usage_error("Specify at least one of the flags -i and -o");
    return a;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc == 1) {
        print_usage();
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--version") {
        std::cout << "tthresh " << version << " (compressed format version " << int(format_version) << ")\n";
        return 0;
    }
    const Args args = parse(argc, argv);
    try {
        std::optional<Tensor> original;
        if (args.input) {
            Tensor t;
            t.sizes = args.sizes;
            t.type = dtype_from_name(*args.type);
            const size_t skip = args.skip.value_or(0);
            t.bytes = read_file(*args.input, skip);
            size_t numel = 1;
            for (uint32_t s : t.sizes)
                numel *= s;
            const size_t expected = numel * dtype_size(t.type);
            if (t.bytes.size() != expected) {
                const size_t found = t.bytes.size() + skip;
                std::cout << "Invalid file size: expected ";
                if (skip > 0)
                    std::cout << skip << " + ";
                std::cout << "(" << t.sizes[0];
                for (size_t k = 1; k < t.sizes.size(); ++k)
                    std::cout << "*" << t.sizes[k];
                std::cout << ")*" << dtype_size(t.type) << " = " << expected + skip << " bytes, but found " << found << " bytes";
                if (skip == 0 && expected < found && found < expected + 1000)
                    std::cout << ". Perhaps the file has a header (use flag -k)?";
                std::cout << std::endl;
                return 1;
            }
            CompressOptions opts;
            std::tie(opts.target, opts.value) = *args.target;
            opts.verbose = args.verbose;
            const std::vector<uint8_t> compressed = compress(t, opts);
            write_file(*args.compressed, compressed);
            const double oldbits = 8.0 * t.bytes.size(), newbits = 8.0 * compressed.size();
            std::cout << "oldbits = " << size_t(oldbits) << ", newbits = " << size_t(newbits)
                      << ", compressionratio = " << oldbits / newbits << ", bpv = " << newbits / numel << std::endl;
            original = std::move(t);
        }
        if (args.output_flag) {
            DecompressOptions opts;
            for (size_t j = 0; j + 1 < args.output.size(); ++j)
                opts.cutout.emplace_back(args.output[j]);
            opts.autocrop = args.autocrop;
            opts.verbose = args.verbose;
            const bool whole = opts.cutout.empty() && !opts.autocrop;
            const Tensor result = decompress(read_file(*args.compressed), opts);
            write_file(args.output.back(), result.bytes);
            if (original && whole) {
                const ErrorStats s = compare(*original, result);
                std::cout << "eps = " << s.eps << ", rmse = " << s.rmse << ", psnr = " << s.psnr << std::endl;
            }
        }
    } catch (const std::invalid_argument& e) {
        usage_error(e.what());
    } catch (const std::exception& e) {
        std::cout << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
