# Changelog

tthresh follows [semantic versioning](https://semver.org). The version is set in
`project()` in `CMakeLists.txt`, and `tthresh --version` prints it. Compressed
files carry their own format version, which changes only when the format does;
a change of format is a major release.

## 2.1.0 (2026-12-23)

As an exception to the rule above, this minor release changes the compressed format,
because 2.0.0 had been out for only five days.

- New compressed format (format version 2): files from 2.0.0 cannot be read, nor can
  2.0.0 read files from this version. Decompress them with 2.0.0.
- The core's quantization step is now any real number, chosen to meet the error
  target exactly, instead of a power of two with a partially coded last bit plane.
  Core and factor errors are balanced in the same search.
- Smaller dead zone, and coefficients are reconstructed at the mean of their interval.
- Coefficients next to significant ones are coded in the context of their neighbors.

## 2.0.0 (2026-12-18)

A rewrite of the codec and the code base. Files from 1.x cannot be read; decompress
them with tthresh 1.x.

- New compressed format (TTH2, format version 1): range coder, adaptive run-length
  coding of the core bit planes, closed-loop DPCM for the factors, and a rounding
  model for integer outputs. Files are smaller at every accuracy, and markedly so at
  low bit rates.
- Below 1 bit per value, singular vectors are dropped when that gives a smaller file
  (after Baert and Vannieuwenhoven's ATC).
- Several times faster compression and decompression, with OpenMP and optional BLAS.
- A library API (`tthresh.hpp`) next to the command-line tool, which keeps the 1.x
  flags. Changes: `-k` takes any byte count, `-d` is the same as `-v`, arguments are
  checked more strictly, Lanczos cutouts are fixed, and `--version` is new.
- C++20, CMake 3.20, Eigen 5.0.1 (downloaded if not installed).
- Hardened decoder: header checks, golden-file regression tests, sanitizer builds,
  a fuzzer, and CI on Linux, macOS and Windows.

## 1.x

The original implementation, described in the TVCG 2020 paper. It had no
version numbers; it is the history of the `master` branch up to commit 2dbad4e, tagged `v1.0.0`.
