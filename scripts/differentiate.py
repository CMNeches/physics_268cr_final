#!/usr/bin/env python3

#import packages
import csv
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from growth import moore_neighborhood, find_empty_neighbors

# parameters
l = 40
d = 0.002
b = 0.5
b0 = 0
b_max = 1
mu = 0.01
sigma = 0.02
b_max = 1 - d
kappa = 0.015
x_div = 0.5
x0 = 0.05
d_t = 0.05
p_s = 0.5
niche_rad = 5

# occupancy grid
occ = np.ones((l, l), dtype=int)
traits = np.full((l, l), b0, dtype=float)


# evolve a step
def kill(grid, traits, x, r, c):
    grid[r, c] = 0
    traits[r, c] = 0
    x[r, c] = 0


def place_daughter(grid, traits, r, c, mu, sigma, b_max, neighbor_fn, rng):
    empties = find_empty_neighbors(grid, r, c, neighbor_fn)
    if not empties:
        return None
    daughter = empties[rng.integers(len(empties))]
    grid[daughter] = 1
    trait = traits[r, c]
    if rng.random() < mu:
        trait = trait + rng.normal(0, sigma)
    traits[daughter] = np.clip(trait, 0, b_max)
    return daughter


def micro_step_evo(grid, traits, x, niche, b, d, b0, mu, sigma, b_max, neighbor_fn, rng, neutral=False):
    occupied = np.argwhere(grid == 1)
    if len(occupied) == 0:
        return "none"
    r, c = occupied[rng.integers(len(occupied))]

    # base death (any cell)
    if rng.random() < d:
        kill(grid, traits, x, r, c)
        return "die"

    # terminal: never divides, turns over
    if x[r, c] >= 1:
        if rng.random() < d_t:
            kill(grid, traits, x, r, c)
            return "die"
        return "none"

    # stem: maintained only in the niche; self-renews with probability p_s
    if x[r, c] == 0:
        if not niche[r, c]:
            x[r, c] = x0
            return "exit_niche"
        if rng.random() < b:
            daughter = place_daughter(grid, traits, r, c, mu, sigma, b_max, neighbor_fn, rng)
            if daughter is None:
                return "blocked"
            x[daughter] = 0.0 if (niche[daughter] and rng.random() < p_s) else x0
            return "divide"
        return "none"

    # progenitor: divide while young, then differentiate
    label = "none"
    if x[r, c] < x_div and rng.random() < b:
        daughter = place_daughter(grid, traits, r, c, mu, sigma, b_max, neighbor_fn, rng)
        if daughter is None:
            label = "blocked"
        else:
            x[daughter] = x[r, c]
            label = "divide"
    speed = diff_speed if neutral else diff_speed * (1 - traits[r, c])
    x[r, c] = min(x[r, c] + speed, 1.0)
    return label

# simulate the step
# simulate the step
def sim_evo(grid, traits, x, niche, b, d, b0, mu, sigma, b_max, neighbor_fn, rng, n_gens,
            neutral=False, verbose=False, report_every=25):
    hist = {"cells": [], "stem": [], "progenitor": [], "terminal": [], "block_mean": []}
    t0 = time.time()
    for gen in range(n_gens):
        n = grid.sum()
        if n == 0:
            if verbose:
                print(f"    extinct at generation {gen}")
            break
        for _ in range(n):
            micro_step_evo(grid, traits, x, niche, b, d, b0, mu, sigma, b_max, neighbor_fn, rng, neutral)
        alive = grid == 1
        hist["cells"].append(int(alive.sum()))
        hist["stem"].append(int((alive & (x == 0)).sum()))
        hist["progenitor"].append(int((alive & (x > 0) & (x < 1)).sum()))
        hist["terminal"].append(int((alive & (x >= 1)).sum()))
        hist["block_mean"].append(float(traits[alive].mean()) if alive.any() else 0.0)
        if verbose and ((gen + 1) % report_every == 0 or gen + 1 == n_gens):
            print(f"    gen {gen + 1:5d}/{n_gens} | cells {hist['cells'][-1]:5d} | "
                  f"stem {hist['stem'][-1]:4d} | prog {hist['progenitor'][-1]:5d} | "
                  f"term {hist['terminal'][-1]:5d} | mean block {hist['block_mean'][-1]:.4f} | "
                  f"{time.time() - t0:6.1f} s", flush=True)
    return {k: np.array(v) for k, v in hist.items()}

# build the niche: a disk of radius niche_rad in the middle of the grid
def make_niche(size, radius):
    i, j = np.indices((size, size))
    return (i - size / 2 + 0.5) ** 2 + (j - size / 2 + 0.5) ** 2 <= radius ** 2


# empty tissue with n_founders stem cells placed at random inside the niche
def make_tissue(size, rng, n_founders=3):
    niche = make_niche(size, niche_rad)
    grid = np.zeros((size, size), dtype=int)
    traits = np.full((size, size), 0.0)
    x = np.zeros((size, size), dtype=float)
    sites = np.argwhere(niche)
    for r, c in sites[rng.choice(len(sites), n_founders, replace=False)]:
        grid[r, c] = 1
        traits[r, c] = b0
    return grid, traits, x, niche


# tests
def run_tests():
    rng = np.random.default_rng(0)
    size = 20

    # neutral: block slows differentiation only when neutral=False
    for neutral, should_move in [(True, True), (False, False)]:
        g = np.zeros((size, size), dtype=int)
        t = np.zeros((size, size), dtype=float)
        xx = np.zeros((size, size), dtype=float)
        nich = np.zeros((size, size), dtype=bool)
        g[10, 10], t[10, 10], xx[10, 10] = 1, 1.0, 0.6
        micro_step_evo(g, t, xx, nich, 0.0, 0.0, b0, 0.0, sigma, b_max, moore_neighborhood,
                       rng, neutral=neutral)
        moved = xx[10, 10] > 0.6
        assert moved == should_move, \
            f"neutral={neutral}: x went 0.6 -> {xx[10, 10]:.3f}, expected moved={should_move}"

    # terminal cells never divide
    g = np.zeros((size, size), dtype=int)
    t = np.zeros((size, size), dtype=float)
    xx = np.zeros((size, size), dtype=float)
    nich = np.zeros((size, size), dtype=bool)
    g[10, 10], xx[10, 10] = 1, 1.0
    for _ in range(200):
        micro_step_evo(g, t, xx, nich, 1.0, 0.0, b0, 0.0, sigma, b_max, moore_neighborhood, rng)
        if g.sum() == 0:
            break
    assert g.sum() <= 1, f"terminal: a terminal cell divided ({g.sum()} cells)"

    # tissue run: stem cells only in the niche, x in [0, 1], empty sites hold nothing,
    # and with mu = 0 the block stays at b0
    grid, traits, x, niche = make_tissue(size, rng)
    sim_evo(grid, traits, x, niche, b, d, b0, 0.0, sigma, b_max, moore_neighborhood, rng, 100)
    alive = grid == 1
    assert not (alive & (x == 0) & ~niche).any(), "a stem cell exists outside the niche"
    assert x.min() >= 0 and x.max() <= 1, "x outside [0, 1]"
    assert np.all(x[~alive] == 0) and np.all(traits[~alive] == 0), "an empty site kept state"
    assert np.all(traits[alive] == b0), "mu = 0: a block value changed"

    print("all tests passed")


# tissue experiment: no mutation, selection and neutral, several seeds each, saved to CSV
def tissue_experiment(seeds, n_gens, size, csv_path, neighbor_fn=moore_neighborhood,
                      modes=("no_mutation", "selection", "neutral"), verbose=True):
    results = []
    runs = [(mode, seed) for mode in modes for seed in seeds]
    for k, (mode, seed) in enumerate(runs):
        rng = np.random.default_rng(seed)
        grid, traits, x, niche = make_tissue(size, rng)
        run_mu = 0.0 if mode == "no_mutation" else mu
        if verbose:
            print(f"[{k + 1}/{len(runs)}] {mode}, seed {seed}: L={size}, b={b}, d={d}, "
                  f"mu={run_mu}, sigma={sigma}, {n_gens} generations", flush=True)
        t0 = time.time()
        h = sim_evo(grid, traits, x, niche, b, d, b0, run_mu, sigma, b_max, neighbor_fn, rng,
                    n_gens, neutral=(mode == "neutral"), verbose=verbose,
                    report_every=max(n_gens // 10, 1))
        results.append(dict(mode=mode, seed=seed, hist=h, final_grid=grid.copy(),
                            final_x=x.copy(), final_traits=traits.copy()))
        if verbose:
            n = len(h["cells"])
            end = (f"extinct at generation {n}" if n < n_gens else
                   f"final cells {h['cells'][-1]}, mean block {h['block_mean'][-1]:.4f}")
            print(f"    done in {time.time() - t0:.1f} s: {end}", flush=True)

    keys = ["cells", "stem", "progenitor", "terminal", "block_mean"]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "seed", "L", "b", "d", "mu", "sigma", "generation"] + keys)
        for r in results:
            run_mu = 0.0 if r["mode"] == "no_mutation" else mu
            for gen in range(len(r["hist"]["cells"])):
                w.writerow([r["mode"], r["seed"], size, b, d, run_mu, sigma, gen + 1]
                           + [r["hist"][k][gen] for k in keys])
    if verbose:
        print(f"saved {csv_path}")
    return results


# plot tissue size, cell-type composition, mean block, and final tissues
def plot_tissue(results, path):
    colors = {"no_mutation": "#1f77b4", "selection": "#d62728", "neutral": "#7f7f7f"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    ax = axes[0, 0]
    for r in results:
        ax.plot(r["hist"]["cells"], color=colors[r["mode"]], lw=1, alpha=0.8)
    for mode, col in colors.items():
        ax.plot([], [], color=col, label=mode)
    ax.set(xlabel="generation", ylabel="cells", title="Tissue size")
    ax.legend(fontsize=8)

    base = next(r for r in results if r["mode"] == "no_mutation")
    ax = axes[0, 1]
    for key, col in [("stem", "#2ca02c"), ("progenitor", "#ff7f0e"), ("terminal", "#9467bd")]:
        ax.plot(base["hist"][key], color=col, lw=1.2, label=key)
    ax.set(xlabel="generation", ylabel="cells",
           title=f"Cell types, no mutation (seed {base['seed']})")
    ax.legend(fontsize=8)

    ax = axes[0, 2]
    for r in results:
        if r["mode"] != "no_mutation":
            ax.plot(r["hist"]["block_mean"], color=colors[r["mode"]], lw=1, alpha=0.8)
    ax.set(xlabel="generation", ylabel="mean block", ylim=(0, 1),
           title="Differentiation block (selection vs neutral)")

    for ax, mode in zip(axes[1], ["no_mutation", "selection", "neutral"]):
        r = next((r for r in results if r["mode"] == mode), None)
        if r is None:
            ax.axis("off")
            continue
        img = np.where(r["final_grid"] == 1, r["final_x"], np.nan)
        im = ax.imshow(img, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax.contour(make_niche(len(img), niche_rad), levels=[0.5], colors="w", linewidths=0.8)
        ax.set_title(f"final tissue, {mode} (color = x; white = niche)", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes[1].tolist(), shrink=0.8, label="differentiation level x")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    figs, data = os.path.join(here, "..", "figs"), os.path.join(here, "..", "data")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(data, exist_ok=True)

    run_tests()
    results = tissue_experiment(seeds=[0, 1, 2], n_gens=2000, size=l,
                                csv_path=os.path.join(data, "tissue.csv"))
    plot_tissue(results, os.path.join(figs, "tissue.png"))
