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
l = 30
d = 0.45
b0 = 0.5
mu = 0.01
sigma = 0.02
b_max = 1 - d

# occupancy grid
occ = np.ones((l, l), dtype=int)
traits = np.full((l, l), b0, dtype=float)


# evolve a step
def micro_step_evo(grid, traits, d, b0, mu, sigma, b_max, neighbor_fn, rng, neutral=False):
    occupied = np.argwhere(grid == 1)
    if len(occupied) == 0:
        return "none"
    r, c = occupied[rng.integers(len(occupied))]
    u = rng.random()
    b = b0 if neutral else traits[r, c]
    if u < b:
        empties = find_empty_neighbors(grid, r, c, neighbor_fn)
        if not empties:
            return "blocked"
        daughter = empties[rng.integers(len(empties))]
        grid[daughter] = 1
        trait = traits[r, c]
        if rng.random() < mu:
            trait = trait + rng.normal(0, sigma)
        traits[daughter] = np.clip(trait, 0, b_max)
        return "divide"
    elif u < b + d:
        grid[r, c] = 0
        traits[r, c] = 0
        return "die"
    else:
        return "none"


# simulate the step
def sim_evo(grid, traits, d, b0, mu, sigma, b_max, neighbor_fn, rng, n_gens,
            neutral=False, verbose=False, report_every=25):
    occ, trait_mean, trait_sd = [], [], []
    t0 = time.time()
    for gen in range(n_gens):
        n = grid.sum()
        if n == 0:
            if verbose:
                print(f"    extinct at generation {gen}")
            break
        for _ in range(n):
            micro_step_evo(grid, traits, d, b0, mu, sigma, b_max, neighbor_fn, rng, neutral)
        occ.append(grid.sum() / grid.size)
        alive = traits[grid == 1]
        trait_mean.append(alive.mean() if alive.size else 0.0)
        trait_sd.append(alive.std() if alive.size else 0.0)
        if verbose and ((gen + 1) % report_every == 0 or gen + 1 == n_gens):
            print(f"    gen {gen + 1:5d}/{n_gens} | cells {grid.sum():5d} | "
                  f"occupancy {occ[-1]:.3f} | mean b {trait_mean[-1]:.4f} | "
                  f"sd b {trait_sd[-1]:.4f} | {time.time() - t0:6.1f} s", flush=True)
    return np.array(occ), np.array(trait_mean), np.array(trait_sd)

# tests
def run_tests():
    rng = np.random.default_rng(0)
    size = 20

    # no mutation: every living cell keeps exactly b0
    g = np.ones((size, size), dtype=int)
    t = np.full((size, size), b0, dtype=float)
    sim_evo(g, t, d, b0, 0.0, sigma, b_max, moore_neighborhood, rng, 20)
    assert np.all(t[g == 1] == b0), "mu = 0: a living cell's trait changed"
    assert np.all(t[g == 0] == 0), "mu = 0: an empty site kept a trait"

    # inheritance: a daughter copies its parent's trait exactly when mu = 0
    g = np.zeros((size, size), dtype=int)
    t = np.zeros((size, size), dtype=float)
    g[10, 10], t[10, 10] = 1, 0.4
    for _ in range(1000):
        if micro_step_evo(g, t, 0.0, b0, 0.0, sigma, b_max, moore_neighborhood, rng) == "divide":
            break
    assert g.sum() == 2, f"inheritance: expected 2 cells, got {g.sum()}"
    assert np.all(t[g == 1] == 0.4), f"inheritance: traits {t[g == 1]}, expected 0.4"

    # consistency: empty sites have trait 0, all traits stay in [0, b_max]
    g = np.ones((size, size), dtype=int)
    t = np.full((size, size), b0, dtype=float)
    sim_evo(g, t, d, b0, 1.0, 0.2, b_max, moore_neighborhood, rng, 30)
    assert np.all(t[g == 0] == 0), "consistency: an empty site kept a trait"
    assert t.min() >= 0 and t.max() <= b_max, f"consistency: traits outside [0, {b_max}]"

    # neutral: division ignores the trait; with selection it follows the trait
    trials = 4000
    for neutral, expected in [(True, {0.1: 0.3, 0.5: 0.3}), (False, {0.1: 0.1, 0.5: 0.5})]:
        for trait, target in expected.items():
            n_divide = 0
            for _ in range(trials):
                g = np.zeros((size, size), dtype=int)
                t = np.zeros((size, size), dtype=float)
                g[10, 10], t[10, 10] = 1, trait
                if micro_step_evo(g, t, 0.0, 0.3, 0.0, sigma, b_max, moore_neighborhood,
                                  rng, neutral=neutral) == "divide":
                    n_divide += 1
            frac = n_divide / trials
            mode = "neutral" if neutral else "selection"
            assert abs(frac - target) < 0.03, \
                f"{mode}, trait {trait}: division fraction {frac:.3f}, expected ~{target}"

    print("all tests passed")


# evolution experiment: selection vs neutral, several seeds each, saved to CSV
def evolve_experiment(seeds, n_gens, size, csv_path, neighbor_fn=moore_neighborhood,
                      verbose=True):
    results = []
    runs = [(mode, seed) for mode in ["selection", "neutral"] for seed in seeds]
    for k, (mode, seed) in enumerate(runs):
        g = np.ones((size, size), dtype=int)
        t = np.full((size, size), b0, dtype=float)
        if verbose:
            print(f"[{k + 1}/{len(runs)}] {mode}, seed {seed}: L={size}, d={d}, b0={b0}, "
                  f"mu={mu}, sigma={sigma}, {n_gens} generations", flush=True)
        t0 = time.time()
        occ, tmean, tsd = sim_evo(g, t, d, b0, mu, sigma, b_max, neighbor_fn,
                                  np.random.default_rng(seed), n_gens,
                                  neutral=(mode == "neutral"), verbose=verbose,
                                  report_every=max(n_gens // 10, 1))
        results.append(dict(mode=mode, seed=seed, occ=occ, trait_mean=tmean, trait_sd=tsd))
        if verbose:
            end = (f"extinct at generation {len(occ)}" if len(occ) < n_gens else
                   f"final occupancy {occ[-1]:.3f}, mean b {tmean[-1]:.4f} "
                   f"(started {b0}, max {b_max})")
            print(f"    done in {time.time() - t0:.1f} s: {end}", flush=True)

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "seed", "L", "d", "b0", "mu", "sigma", "generation",
                    "occupancy", "trait_mean", "trait_sd"])
        for r in results:
            for gen, (o, m, s) in enumerate(zip(r["occ"], r["trait_mean"], r["trait_sd"]),
                                            start=1):
                w.writerow([r["mode"], r["seed"], size, d, b0, mu, sigma, gen,
                            f"{o:.6f}", f"{m:.6f}", f"{s:.6f}"])
    if verbose:
        print(f"saved {csv_path}")
    return results


# plot mean trait, occupancy and trait spread vs generation for every run
def plot_evolution(results, path, rho_ref=0.59):
    colors = {"selection": "#d62728", "neutral": "#7f7f7f"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for r in results:
        gens = np.arange(1, len(r["occ"]) + 1)
        kw = dict(color=colors[r["mode"]], lw=1, alpha=0.8)
        axes[0].plot(gens, r["trait_mean"], **kw)
        axes[1].plot(gens, r["occ"], **kw)
        axes[2].plot(gens, r["trait_sd"], **kw)
    axes[0].axhline(b0, color="k", ls=":", lw=0.8)
    axes[0].axhline(b_max, color="k", ls="--", lw=0.8)
    axes[0].set(xlabel="generation", ylabel="mean division probability b",
                title=f"Mean trait (dotted: b0={b0}, dashed: b_max={b_max:.2f})")
    axes[1].axhline(rho_ref, color="k", ls=":", lw=0.8)
    axes[1].set(xlabel="generation", ylabel="occupancy", ylim=(0, 1.02),
                title=f"Occupancy (dotted: Milestone 1, lambda={d / b0:.2f})")
    axes[2].set(xlabel="generation", ylabel="trait standard deviation",
                title="Variation available to selection")
    for mode, col in colors.items():
        axes[0].plot([], [], color=col, label=mode)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    figs, data = os.path.join(here, "..", "figs"), os.path.join(here, "..", "data")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(data, exist_ok=True)

    # checks
    print(traits.shape, traits.dtype, traits.mean())
    print((traits[occ == 1] == b0).all())

    run_tests()
    results = evolve_experiment(seeds=[0, 1, 2], n_gens=2000, size=l,
                                csv_path=os.path.join(data, "evolve.csv"))
    plot_evolution(results, os.path.join(figs, "evolve.png"))
