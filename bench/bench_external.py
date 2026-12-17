#!/usr/bin/env python3
"""Runs SZ3 and ZFP on the datasets of bench.py and writes the same JSON lines.

    python3 bench/bench_external.py --sz3 path/to/sz3 --zfp path/to/zfp \
        --data-dir DIR --out results.jsonl --targets 31 41 51 61

Targets are standard PSNR values: SZ3 gets them directly (-M PSNR). ZFP has
no PSNR mode, so it runs in fixed-accuracy mode with absolute tolerances
spaced 5 dB apart, covering the target range. Neither tool reads
8/16-bit integers: those are fed as float32, and the output is rounded and
clamped to the original type before measuring (as a user would have to).
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import DATASETS, run  # noqa: E402


def measure(ref, dtype, dec_path, comp_path):
    rec = np.fromfile(dec_path, dtype=np.float32).astype(np.float64)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        rec = np.clip(np.round(rec), info.min, info.max)
    rmse = float(np.sqrt(np.mean((ref - rec) ** 2)))
    nbytes = os.path.getsize(comp_path)
    vrange = ref.max() - ref.min()
    return dict(bytes=nbytes, bpv=8 * nbytes / ref.size, ratio=ref.size * np.dtype(dtype).itemsize / nbytes,
                psnr=20 * np.log10(vrange / rmse) if rmse > 0 else float("inf"), rmse=rmse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sz3")
    ap.add_argument("--zfp")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--targets", nargs="+", type=float, default=[31, 41, 51, 61])
    ap.add_argument("--only", nargs="*", help="substrings of dataset names to run")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp, open(args.out, "a") as out:
        src, comp, dec = (os.path.join(tmp, f) for f in ("in.f32", "c.bin", "d.f32"))
        for fname, _, sizes, dtype in DATASETS:
            path = os.path.join(args.data_dir, fname)
            if not os.path.exists(path) or (args.only and not any(o in fname for o in args.only)):
                continue
            ref = np.fromfile(path, dtype=dtype).astype(np.float64)
            vrange = float(ref.max() - ref.min())
            if dtype == np.float32:
                src_path = path
            else:
                ref.astype(np.float32).tofile(src)
                src_path = src
            dims = list(map(str, sizes))
            runs = []
            if args.sz3:
                for t in args.targets:
                    base = [args.sz3, "-f", "-3", *dims]
                    runs.append(("sz3", t, base + ["-i", src_path, "-z", comp, "-M", "PSNR", str(t)],
                                 base + ["-z", comp, "-o", dec, "-M", "PSNR", str(t)]))
            if args.zfp:
                # RMSE of fixed-accuracy ZFP is roughly tol/4; sweep to cover the targets
                lo, hi = min(args.targets) - 40, max(args.targets) + 6  # ZFP errors are far below its tolerance
                for e in np.arange(lo, hi + 1e-9, 5.0):
                    tol = vrange * 10 ** (-e / 20)
                    base = [args.zfp, "-f", "-3", *dims, "-a", str(float(tol))]
                    runs.append(("zfp", float(e), base + ["-i", src_path, "-z", comp],
                                 base + ["-z", comp, "-o", dec]))
            for label, target, ccmd, dcmd in runs:
                tc, mc, _ = run(ccmd)
                td, md, _ = run(dcmd)
                row = dict(label=label, dataset=fname.split("_")[0], target=target,
                           **measure(ref, dtype, dec, comp),
                           t_comp=tc, t_decomp=td, mem_comp=mc, mem_decomp=md)
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(f"{label} {row['dataset']:10s} {target:5.1f}: {row['bpv']:.4f} bpv, "
                      f"PSNR {row['psnr']:.2f} dB, {tc:.1f}s / {td:.1f}s", flush=True)


if __name__ == "__main__":
    main()
