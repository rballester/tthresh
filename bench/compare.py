#!/usr/bin/env python3
"""Compares benchmark runs (from bench.py): BD-rate, speed, memory, and R-D plots.

    python3 bench/compare.py baseline.jsonl new.jsonl [--plot rd.png]

BD-rate (Bjontegaard delta rate) is the average bitrate difference between
two rate-distortion curves over their common PSNR range; negative means the
second run needs fewer bits for the same quality.
"""
import argparse
import json
from collections import defaultdict

import numpy as np


def load(path):
    runs = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        runs[r["dataset"]].append(r)
    return runs


def curve(rows, min_psnr=-np.inf):
    pts = sorted({(r["psnr"], r["bpv"]) for r in rows if np.isfinite(r["psnr"]) and r["psnr"] >= min_psnr})
    psnr, bpv = map(np.array, zip(*pts))
    # Keep a monotone curve (a higher target can saturate, e.g. lossless integer data)
    keep = np.concatenate([[True], np.diff(bpv) > 0])
    return psnr[keep], bpv[keep]


def bd_rate(a, b, min_psnr=-np.inf):
    """Average % rate change of b relative to a, by piecewise-linear interpolation of log-rate over PSNR."""
    (pa, ra), (pb, rb) = curve(a, min_psnr), curve(b, min_psnr)
    lo, hi = max(pa.min(), pb.min()), min(pa.max(), pb.max())
    if hi <= lo:
        return float("nan")
    grid = np.linspace(lo, hi, 200)
    la, lb = np.interp(grid, pa, np.log(ra)), np.interp(grid, pb, np.log(rb))
    return 100 * (np.exp(np.mean(lb - la)) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--plot")
    ap.add_argument("--min-psnr", type=float, default=-np.inf, help="restrict BD-rate to PSNRs above this")
    args = ap.parse_args()
    base, new = load(args.base), load(args.new)
    print(f"{'dataset':10s} {'BD-rate':>8s} {'comp time':>16s} {'decomp time':>16s} {'peak mem (GB)':>18s}")
    for name in base:
        if name not in new:
            continue
        a, b = base[name], new[name]
        tc = sum(r["t_comp"] for r in a), sum(r["t_comp"] for r in b)
        td = sum(r["t_decomp"] for r in a), sum(r["t_decomp"] for r in b)
        mem = max(max(r["mem_comp"], r["mem_decomp"]) for r in a) / 2**30, max(max(r["mem_comp"], r["mem_decomp"]) for r in b) / 2**30
        print(f"{name:10s} {bd_rate(a, b, args.min_psnr):+7.1f}% {tc[0]:6.1f}s->{tc[1]:5.1f}s {td[0]:6.1f}s->{td[1]:5.1f}s {mem[0]:7.2f} -> {mem[1]:5.2f}")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = [n for n in base if n in new]
        fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.6))
        for ax, name in zip(np.atleast_1d(axes), names):
            for runs, label, style in ((base, "baseline", "o--"), (new, "new", "s-")):
                p, r = curve(runs[name])
                ax.plot(r, p, style, label=label, markersize=4)
            ax.set_xscale("log")
            ax.set_title(name)
            ax.set_xlabel("bits per value")
            ax.grid(alpha=0.3)
        np.atleast_1d(axes)[0].set_ylabel("PSNR (dB)")
        np.atleast_1d(axes)[0].legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)


if __name__ == "__main__":
    main()
