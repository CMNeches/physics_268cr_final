#!/usr/bin/env python3

#import packages
import argparse
import csv
import os
import time
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from turing import rd_step, rd_steady
import peds_turing as pt

CATEGORIES = ["no change", "nucleated", "erased", "flooded"]
CAT_COLORS = ["#d9d9d9", "#2ca02c", "#d62728", "#9467bd"]
min_gain = 3      # new niche sites needed to call a nucleation
min_cover = 5     # original niche sites the disk must cover before "erased" can be called
margin = 2        # new niche within R + margin of the center counts as "near the disk"
flood_area = 50   # a disk must be bigger than a few spots (~16 sites each) to count as flooded


def disk(size, center, radius):
    i, j = np.indices((size, size))
    di = np.minimum(np.abs(i - center[0]), size - np.abs(i - center[0]))   # periodic distance
    dj = np.minimum(np.abs(j - center[1]), size - np.abs(j - center[1]))
    return di ** 2 + dj ** 2 <= radius ** 2


def run_point(args):
    s, radius, seed, u0, v0, t_on, t_off = args
    size = len(u0)
    th = pt.niche_threshold
    niche0 = u0 > th
    center = np.unravel_index(np.argmin(u0), u0.shape)
    patch = disk(size, center, radius)
    near = disk(size, center, radius + margin)
    source = s * patch

    u, v = u0.copy(), v0.copy()
    for _ in range(t_on):
        u, v = rd_step(u, v, pt.rd_a, pt.rd_b, pt.rd_d, pt.rd_gamma, pt.rd_dt, source)
    niche_on = u > th
    u_on = u.copy()
    for _ in range(t_off):
        u, v = rd_step(u, v, pt.rd_a, pt.rd_b, pt.rd_d, pt.rd_gamma, pt.rd_dt)
    niche_off = u > th

    covered = int((niche0 & patch).sum())
    gain = int((niche_on & ~niche0 & near).sum())
    kept = int((niche_off & niche_on & ~niche0 & near).sum())
    in_patch = (niche_on & patch).sum() / patch.sum()
    if covered >= min_cover and not (niche_on & patch).any():
        cat = 2
    elif patch.sum() > flood_area and in_patch >= 0.9:
        cat = 3
    elif gain >= min_gain:
        cat = 1
    else:
        cat = 0
    return dict(s=s, radius=radius, seed=seed, category=cat, covered=covered, gain=gain,
                memory=kept / gain if gain else np.nan,
                niche_in_patch=float(in_patch), patch_area=int(patch.sum()),
                u_patch_mean=float(u_on[patch].mean()), u_patch_sd=float(u_on[patch].std()),
                lost_far=int((niche0 & ~niche_on & ~near).sum()),
                gained_far=int((niche_on & ~niche0 & ~near).sum()))


def run_tests():
    rng = np.random.default_rng(0)
    u0, v0 = rd_steady(40, pt.rd_a, pt.rd_b, pt.rd_d, pt.rd_gamma, pt.rd_dt, 30000, rng)
    assert disk(10, (0, 0), 1).sum() == 5, "periodic disk wrong"
    none = run_point((0.0, 3, 0, u0, v0, 3000, 0))
    assert none["category"] == 0 and none["gain"] == 0, f"no source changed the niche: {none}"
    mid = run_point((0.3, 18, 0, u0, v0, 8000, 0))
    assert mid["category"] == 2, f"a moderate tissue-wide source did not erase: {mid}"
    big = run_point((1.0, 18, 0, u0, v0, 8000, 0))
    assert big["category"] == 3, f"a strong tissue-wide source did not flood: {big}"
    print("all tests passed")


def plot(results, s_vals, r_vals, path, s_crit):
    def grid_of(key, agg):
        g = np.full((len(r_vals), len(s_vals)), np.nan)
        for i, r in enumerate(r_vals):
            for j, s in enumerate(s_vals):
                vals = [x[key] for x in results if x["s"] == s and x["radius"] == r]
                vals = [v for v in vals if not np.isnan(v)]
                if vals:
                    g[i, j] = agg(vals)
        return g

    mode = grid_of("category", lambda v: np.bincount(np.array(v, dtype=int)).argmax())
    agree = grid_of("category", lambda v: np.bincount(np.array(v, dtype=int)).max() / len(v))
    memory = grid_of("memory", np.mean)
    u_mean = grid_of("u_patch_mean", np.mean)
    ext = [-0.5, len(s_vals) - 0.5, -0.5, len(r_vals) - 0.5]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    ax.imshow(mode, origin="lower", cmap=ListedColormap(CAT_COLORS), vmin=-0.5, vmax=3.5,
              extent=ext, aspect="auto")
    for i in range(len(r_vals)):
        for j in range(len(s_vals)):
            if agree[i, j] < 1:                           # field seeds disagree: mark it
                ax.text(j, i, f"{agree[i, j]:.0%}", ha="center", va="center", fontsize=6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CAT_COLORS]
    ax.legend(handles, CATEGORIES, fontsize=7, loc="upper left")
    ax.set_title("(a) Outcome (majority over field seeds;\nnumbers = agreement where < 100%)")

    ax = axes[1]
    im = ax.imshow(memory, origin="lower", cmap="viridis", vmin=0, vmax=1, extent=ext,
                   aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("(b) Memory: new niche left after\nthe source is switched off")

    ax = axes[2]
    im = ax.imshow(u_mean, origin="lower", cmap="magma", extent=ext, aspect="auto")
    ax.contour(np.arange(len(s_vals)), np.arange(len(r_vals)), u_mean,
               levels=[pt.niche_threshold], colors="c", linewidths=1)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(f"(c) Mean activator in the disk while secreting\n"
                 f"(cyan: u = threshold {pt.niche_threshold:g})")

    for ax in axes:
        ax.set_xticks(range(len(s_vals)), [f"{s:.2g}" for s in s_vals], rotation=60, fontsize=7)
        ax.set_yticks(range(len(r_vals)), [f"{r:g}" for r in r_vals], fontsize=7)
        ax.set(xlabel="secretion rate s per site", ylabel="disk radius R (sites)")
        for sc in s_crit:                                  # your analytic prediction(s)
            ax.axvline(np.interp(np.log(sc), np.log(s_vals), np.arange(len(s_vals))),
                       color="k", ls="--", lw=1)
    fig.suptitle(f"Autocrine secretion into a Turing niche field (a={pt.rd_a}, b={pt.rd_b}, "
                 f"d={pt.rd_d}, gamma={pt.rd_gamma})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3, help="independent field patterns")
    parser.add_argument("--size", type=int, default=80, help="field lattice size")
    parser.add_argument("--n-s", type=int, default=12, help="number of secretion rates")
    parser.add_argument("--s-min", type=float, default=0.02)
    parser.add_argument("--s-max", type=float, default=2.0)
    parser.add_argument("--radii", type=float, nargs="+",
                        default=[0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 13, 16])
    parser.add_argument("--t-on", type=int, default=10000, help="PDE steps with source on")
    parser.add_argument("--t-off", type=int, default=10000, help="PDE steps after switching off")
    parser.add_argument("--spinup", type=int, default=60000)
    parser.add_argument("--s-crit", type=float, nargs="*", default=[],
                        help="analytic critical secretion rate(s) to draw as dashed lines")
    parser.add_argument("--workers", type=int, default=max(os.cpu_count() - 1, 1))
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    figs, data = os.path.join(here, "..", "figs"), os.path.join(here, "..", "data")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(data, exist_ok=True)
    if not args.skip_tests:
        run_tests()

    s_vals = np.geomspace(args.s_min, args.s_max, args.n_s)
    t0 = time.time()
    fields = []
    for seed in range(args.seeds):
        u0, v0 = rd_steady(args.size, pt.rd_a, pt.rd_b, pt.rd_d, pt.rd_gamma, pt.rd_dt,
                           args.spinup, np.random.default_rng(seed))
        fields.append((u0, v0))
        print(f"field seed {seed}: {int((u0 > pt.niche_threshold).sum())} niche sites "
              f"({time.time() - t0:.0f} s)", flush=True)
    jobs = [(float(s), float(r), seed, *fields[seed], args.t_on, args.t_off)
            for seed in range(args.seeds) for r in args.radii for s in s_vals]
    results = []
    with Pool(args.workers) as pool:
        for k, res in enumerate(pool.imap_unordered(run_point, jobs)):
            results.append(res)
            if (k + 1) % 20 == 0 or k + 1 == len(jobs):
                print(f"[{k + 1}/{len(jobs)}] {time.time() - t0:.0f} s", flush=True)

    tag = f"phase_L{args.size}_g{pt.rd_gamma:g}"
    csv_path = os.path.join(data, f"{tag}.csv")
    keys = list(results[0])
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in sorted(results, key=lambda x: (x["seed"], x["radius"], x["s"])):
            w.writerow(r)
    print(f"saved {csv_path}")
    plot(results, list(s_vals), [float(r) for r in args.radii],
         os.path.join(figs, f"{tag}.png"), args.s_crit)
