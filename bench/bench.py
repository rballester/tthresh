#!/usr/bin/env python3
"""Rate-distortion and speed benchmark for tthresh.

For every dataset and PSNR target, compresses and decompresses with the given
binary, then measures the actual error with NumPy (independently of what
tthresh prints). Results are appended as JSON lines.

    python3 bench/bench.py --bin build/tthresh --data-dir DIR --out results.jsonl \
        --targets 30 40 50 60

Datasets are looked up in --data-dir by the file names listed in DATASETS
(see bench/fetch_datasets.sh). Missing files are skipped.

PSNR here is the standard definition, 20*log10((max-min)/rmse). Note that
tthresh's -p flag uses (max-min)/2 as the peak, i.e. 6.02 dB lower.
"""
import argparse
import json
import os
import re
import subprocess
import tempfile
import time

import numpy as np

DATASETS = [
    # file name, tthresh type, sizes (x fastest), numpy dtype
    ("bonsai_256x256x256_uint8.raw", "uchar", (256, 256, 256), np.uint8),
    ("stent_512x512x174_uint16.raw", "ushort", (512, 512, 174), np.uint16),
    ("duct_193x194x1000_float32.raw", "float", (193, 194, 1000), np.float32),
    ("magnetic_reconnection_512x512x512_float32.raw", "float", (512, 512, 512), np.float32),
    ("lung_512_512_512_uint8.raw", "uchar", (512, 512, 512), np.uint8),
]


def run(cmd):
    """Runs cmd under /usr/bin/time -l (macOS) or -v (GNU); returns (seconds, peak bytes, stdout)."""
    timer = ["/usr/bin/time", "-l"] if os.uname().sysname == "Darwin" else ["/usr/bin/time", "-v"]
    t0 = time.perf_counter()
    p = subprocess.run(timer + cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{p.stdout}\n{p.stderr}")
    m = re.search(r"(\d+)\s+maximum resident set size", p.stderr)  # bytes on macOS
    peak = int(m.group(1)) if m else None
    if m is None:
        m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", p.stderr)
        peak = int(m.group(1)) * 1024 if m else None
    return elapsed, peak, p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--targets", nargs="+", type=float, default=[30, 40, 50, 60])
    ap.add_argument("--only", nargs="*", help="substrings of dataset names to run")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp, open(args.out, "a") as out:
        comp, dec = os.path.join(tmp, "c.tth"), os.path.join(tmp, "d.raw")
        for fname, ttype, sizes, dtype in DATASETS:
            path = os.path.join(args.data_dir, fname)
            if not os.path.exists(path) or (args.only and not any(o in fname for o in args.only)):
                continue
            ref = np.fromfile(path, dtype=dtype).astype(np.float64)
            vrange = ref.max() - ref.min()
            for target in args.targets:
                tc, mc, _ = run([args.bin, "-i", path, "-t", ttype, "-s", *map(str, sizes),
                                 "-p", str(target), "-c", comp])
                td, md, _ = run([args.bin, "-c", comp, "-o", dec])
                rec = np.fromfile(dec, dtype=dtype).astype(np.float64)
                rmse = float(np.sqrt(np.mean((ref - rec) ** 2)))
                nbytes = os.path.getsize(comp)
                row = dict(label=args.label, dataset=fname.split("_")[0], target=target,
                           bytes=nbytes, bpv=8 * nbytes / ref.size, ratio=ref.nbytes / nbytes,
                           psnr=20 * np.log10(vrange / rmse) if rmse > 0 else float("inf"),
                           rmse=rmse, t_comp=tc, t_decomp=td, mem_comp=mc, mem_decomp=md)
                print(json.dumps(row), flush=True)
                out.write(json.dumps(row) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
