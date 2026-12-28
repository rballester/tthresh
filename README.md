# tthresh

## TTHRESH: Tensor Compression for Multidimensional Visual Data

This is an **open-source C++ implementation** written by [Rafael Ballester-Ripoll](https://www.ie.edu/school-human-sciences-technology/we-are-hst/people/faculty/rafael-ballester-ripoll/) (rafael.ballester@ie.edu) of the compressor developed in [TTHRESH: Tensor Compression for Multidimensional Visual Data (R. Ballester-Ripoll, P. Lindstrom and R. Pajarola)](https://arxiv.org/pdf/1806.05952.pdf). It is intended for Cartesian grid data of **3 or more dimensions**, and leverages the higher-order singular value decomposition (HOSVD), a generalization of the SVD to 3 and more dimensions.

If you use TTHRESH for a scientific publication, please cite one or both of these papers:

- [*TTHRESH: Tensor Compression for Multidimensional Visual Data*](https://arxiv.org/abs/1806.05952):
```@article{BLP:19, Author = {Ballester-Ripoll, Rafael and Lindstrom, Peter and Pajarola, Renato}, Journal = {IEEE Transaction on Visualization and Computer Graphics}, Keywords = {visualization, data compression, volume rendering, higher-order decompositions, tensor approximation}, Title = {TTHRESH: Tensor Compression for Multidimensional Visual Data}, Volume = {26}, Issue = {9}, Pages = {2891--2903}, Year = {2019}}```
- [*Lossy Volume Compression Using Tucker Truncation and Thresholding*](http://www.ifi.uzh.ch/en/vmml/publications/lossycompression.html): ```@article{BP:15, year={2015}, issn={0178-2789}, journal={The Visual Computer}, title={Lossy volume compression using {T}ucker truncation and thresholding}, publisher={Springer Berlin Heidelberg}, keywords={Tensor approximation; Data compression; Higher-order decompositions; Tensor rank reduction; Multidimensional data encoding}, author={Ballester-Ripoll, Rafael and Pajarola, Renato}, pages={1--14}}```

For more information on the Tucker transform and tensor-based volume compression, check out our [slides](http://www.ifi.uzh.ch/dam/jcr:00000000-73a0-83b8-ffff-ffffd48b8a42/tensorapproximation.pdf).

### Visual Example (click to enlarge)

"Isotropic fine" turbulence timestep (512x512x512, 32-bit float) from the [Johns Hopkins Turbulence Database](http://turbulence.pha.jhu.edu/newcutout.aspx):

[<img src="https://github.com/rballester/tthresh/blob/master/images/isotropic_fine.png" width="1024" title="Isotropic fine">](https://github.com/rballester/tthresh/raw/master/images/isotropic_fine.png)

### Download

```  
git clone https://github.com/rballester/tthresh.git
```

(or as a [zip file](https://github.com/rballester/tthresh/archive/master.zip)).

### Compilation

You need [CMake](https://cmake.org/) 3.20 or later and a C++20 compiler. [Eigen](https://eigen.tuxfamily.org) is used if installed, and otherwise downloaded automatically (version 5.0.1). OpenMP is optional but strongly recommended (on macOS: `brew install libomp`).

```
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build   # optional: run the tests
```

This produces the executable `build/tthresh`. Useful CMake options:

- `-DTTHRESH_BLAS=ON|OFF`: use a BLAS library for the Tucker decomposition, which makes it several times faster. On by default on macOS (Accelerate); elsewhere, turn it on together with e.g. `-DBLA_VENDOR=Intel10_64lp` (MKL) or `-DBLA_VENDOR=OpenBLAS`.
- `-DTTHRESH_NATIVE=ON`: optimize for the host CPU.
- `-DTTHRESH_FUZZ=ON`: build with AddressSanitizer and UBSan, plus `fuzz_decompress`, a fuzzer for the decompressor (`ASAN_OPTIONS=allocator_may_return_null=1 build/fuzz_decompress 10000 tests/data/*.tth`).

Run the tests with `ctest --test-dir build`.

**Note:** version 2 uses a new compressed format, which is smaller and faster to decode. Version 2.1.0 changed it again, so it cannot read files from 2.0.0. Files compressed with earlier versions must be decompressed with those versions. Compressed files carry a format version, and tthresh refuses files from another format with a clear message. `tthresh --version` prints both versions; see [CHANGELOG.md](CHANGELOG.md) for what changed.

### Usage

**Compression**:

```
tthresh -i <dataset> <options> -c <compressed dataset>
```

**Decompression**:

```
tthresh -c <compressed dataset> -o <decompressed dataset>
```

**Compression + decompression** (this will print both the compression rate and the achieved accuracy):

```
tthresh -i dataset <options> -c <compressed dataset> -o <decompressed dataset>
```

The target accuracy can be specified either as relative error (```-e```), RMSE (```-r```) or PSNR (```-p```).

**Toy example**:

A toy data set (a 3D sphere) is included in the ```data/``` folder. You can test the compressor with it as follows:

```
tthresh -i data/3D_sphere_64_uchar.raw -t uchar -s 64 64 64 -p 30 -c data/comp.raw -o data/decomp.raw
```

### Extra Features

- Use ```-a``` to reconstruct only the data set's bounding box.
- Use ```-k``` when compressing a file to skip its k leading bytes.
- Use [NumPy-like notation](https://docs.scipy.org/doc/numpy-1.13.0/reference/arrays.indexing.html#basic-slicing-and-indexing) immediately after ```-o``` to decimate the data while decompression. For example, ```-o :: :: 0``` will reconstruct only the first z-slice of a volume, ```-o ::2 ::2 ::2``` will decompress only every other voxel along all dimensions, and ```-o ll4 ll4 ll4``` will perform [Lanczos downsampling](https://en.wikipedia.org/wiki/Lanczos_resampling) by a factor of 4. Some result examples for x2 decimation:

[<img src="https://github.com/rballester/tthresh/blob/master/images/decimation.png" width="512" title="Foot">](https://github.com/rballester/tthresh/raw/master/images/decimation.png)

To get more info on the available options, run ```tthresh -h```.

### Benchmarks

`bench/bench.py` measures rate-distortion, speed and memory on real data sets (e.g. from the [Open SciVis Datasets](https://klacansky.com/open-scivis-datasets/)), and `bench/compare.py` compares two runs (BD-rate, timings, plots):

```
python3 bench/bench.py --bin build/tthresh --data-dir <folder with the .raw files> --out new.jsonl
python3 bench/compare.py old.jsonl new.jsonl --plot rd.png
```

### Acknowledgments

This work was partially supported by the [UZH Forschungskredit "Candoc"](http://www.researchers.uzh.ch/en/funding/phd/fkcandoc.html), grant number FK-16-012. I also thank [Enrique G. Paredes](http://www.ifi.uzh.ch/en/vmml/people/current-staff/egparedes.html) for his help with CMake compilation issues.

### Why Tucker?

Tensor-based compression is non-local, in the sense that all compressed coefficients contribute to the reconstruction of each individual voxel (in contrast to e.g. wavelet transforms or JPEG for images, which uses a localized DCT transform). This can be computationally demanding but decorrelates the data at all spatial scales, which has several advantages:

- Very competitive **compression quality**
- Fine bit-rate **granularity**
- **Smooth degradation** at high compression (in particular, no blocking artifacts or temporal glitches)
- Ability to **downsample** in the compressed domain
