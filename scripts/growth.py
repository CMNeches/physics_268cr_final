#!/usr/bin/env python3

# import packages
import csv
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# make 2d grid
l = 50
grid = np.zeros((l, l), dtype=int)

# set a random starting site to 1
row, col = rng.integers(l), rng.integers(l)
grid[row, col] = 1


# von neumann neighborhood
def von_neumann_neighbors(grid, row, col):
    # Dimensions
    rmax, cmax = grid.shape
    # Offsets for von Neumann neighborhood
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    pos = []
    for dr, dc in offsets:
        nr, nc = (row + dr) % rmax, (col + dc) % cmax
        pos.append((nr, nc))
    return pos


# moore neighborhood
def moore_neighborhood(grid, row, col):
    # Dimensions
    rmax, cmax = grid.shape
    # Offsets for Moore neighborhood
    offsets = [(-1, -1), (-1, 0), (-1, 1),
               (0, -1),           (0, 1),
               (1, -1),  (1, 0),  (1, 1)]

    pos = []
    for dr, dc in offsets:
        nr, nc = (row + dr) % rmax, (col + dc) % cmax
        pos.append((nr, nc))
    return pos


def tng(grid, rule, neighbors):
    rows, cols = grid.shape
    new_grid = np.zeros_like(grid)
    for i in range(rows):
        for j in range(cols):
            neighbor_states = [grid[(i + dr) % rows, (j + dc) % cols] for dr, dc in neighbors]
            # Example rule: majority of neighbors alive → live
            if sum(neighbor_states) > len(neighbor_states) / 2:
                new_grid[i, j] = 1
    return new_grid


# find neighbors, adapted from https://stackoverflow.com/questions/77274736/how-to-find-neighbors-in-a-grid
def find_empty_neighbors(grid, row, col, neighbor_fn):
    # Return all empty (0) neighbors of grid[row, col], using neighbor_fn for the neighborhood
    empty_neighbors = []
    for nr, nc in neighbor_fn(grid, row, col):
        if grid[nr, nc] == 0:
            empty_neighbors.append((nr, nc))
    return empty_neighbors


# take a step
def micro_step(grid, b, d, neighbor_fn, rng):
    if b + d > 1 + 1e-12:
        raise ValueError(f"b + d must be <= 1, got b={b}, d={d} (sum {b + d})")
    occupied = np.argwhere(grid == 1)
    if len(occupied) == 0:
        return "none"
    r, c = occupied[rng.integers(len(occupied))]
    u = rng.random()
    if u < b:
        empties = find_empty_neighbors(grid, r, c, neighbor_fn)
        if not empties:
            return "blocked"
        grid[empties[rng.integers(len(empties))]] = 1
        return "divide"
    elif u < b + d:
        grid[r, c] = 0
        return "die"
    else:
        return "none"


# run the simulation for n_gens generations, recording occupancy after each
def sim(grid, b, d, neighbor_fn, rng, n_gens, verbose=False, report_every=25):
    occ = []
    t0 = time.time()
    for gen in range(n_gens):
        n = grid.sum()
        if n == 0:
            if verbose:
                print(f"    extinct at generation {gen}")
            break
        for _ in range(n):
            micro_step(grid, b, d, neighbor_fn, rng)
        occ.append(grid.sum() / grid.size)
        if verbose and ((gen + 1) % report_every == 0 or gen + 1 == n_gens):
            print(f"    gen {gen + 1:5d}/{n_gens} | cells {grid.sum():5d} | "
                  f"occupancy {occ[-1]:.3f} | {time.time() - t0:6.1f} s", flush=True)
    return np.array(occ)


# tests
def run_tests():
    neighborhoods = {"moore": (moore_neighborhood, 8), "von_neumann": (von_neumann_neighbors, 4)}

    corner_expected = {
        "moore": {(49, 49), (49, 0), (49, 1), (0, 49), (0, 1), (1, 49), (1, 0), (1, 1)},
        "von_neumann": {(49, 0), (1, 0), (0, 49), (0, 1)},
    }

    for name, (fn, n) in neighborhoods.items():
        corner = fn(grid, 0, 0)
        assert set(corner) == corner_expected[name], f"{name} corner: got {corner}"
        assert len(set(corner)) == n, f"{name} corner: duplicate positions {corner}"
        assert (0, 0) not in corner, f"{name} corner: cell listed as its own neighbor"

        middle = fn(grid, 10, 10)
        assert len(middle) == n, f"{name} middle: expected {n}, got {len(middle)}"

        empty = find_empty_neighbors(grid, row, col, fn)
        assert len(empty) == n, f"{name} lone founder: expected {n}, got {len(empty)}"

        g = grid.copy()
        first = fn(g, row, col)[0]
        g[first] = 1
        empty = find_empty_neighbors(g, row, col, fn)
        assert len(empty) == n - 1, f"{name} one filled: expected {n - 1}, got {len(empty)}"
        assert first not in empty, f"{name} one filled: filled site still listed as empty"

        g = grid.copy()
        for p in fn(g, row, col):
            g[p] = 1
        empty = find_empty_neighbors(g, row, col, fn)
        assert empty == [], f"{name} surrounded: expected [], got {empty}"

        # division
        g = grid.copy()
        label = micro_step(g, 1.0, 0.0, fn, rng)
        assert label == "divide", f"{name} divide: expected 'divide', got {label}"
        assert g.sum() == 2, f"{name} divide: expected 2 cells, got {g.sum()}"
        new = [tuple(p) for p in np.argwhere(g == 1) if tuple(p) != (row, col)]
        assert new[0] in fn(grid, row, col), f"{name} divide: daughter {new[0]} not a neighbor"

        # death
        g = grid.copy()
        label = micro_step(g, 0.0, 1.0, fn, rng)
        assert label == "die", f"{name} death: expected 'die', got {label}"
        assert g.sum() == 0, f"{name} death: expected 0 cells, got {g.sum()}"

        # blocked
        g = np.ones_like(grid)
        label = micro_step(g, 1.0, 0.0, fn, rng)
        assert label == "blocked", f"{name} blocked: expected 'blocked', got {label}"
        assert g.sum() == g.size, f"{name} blocked: expected {g.size} cells, got {g.sum()}"

    # b + d > 1 is rejected
    try:
        micro_step(grid.copy(), 0.7, 0.5, moore_neighborhood, rng)
        assert False, "b + d > 1 should raise ValueError"
    except ValueError:
        pass

    # empty grid
    g0 = np.zeros_like(grid)
    label = micro_step(g0, 0.5, 0.5, moore_neighborhood, rng)
    assert label == "none", f"empty grid: expected 'none', got {label}"
    assert g0.sum() == 0, f"empty grid: expected 0 cells, got {g0.sum()}"

    # division probability
    trials = 10000
    n_divide = 0
    for _ in range(trials):
        if micro_step(grid.copy(), 0.3, 0.0, moore_neighborhood, rng) == "divide":
            n_divide += 1
    frac = n_divide / trials
    assert 0.28 < frac < 0.32, f"division fraction: expected ~0.3, got {frac:.3f}"

    # sim: growth fills the grid
    occ = sim(grid.copy(), 1.0, 0.0, moore_neighborhood, rng, 200)
    assert np.all(np.diff(occ) >= 0), "growth: occupancy decreased with d = 0"
    assert occ[-1] == 1.0, f"growth: expected a full grid, got occupancy {occ[-1]:.3f}"

    # sim: extinction stops early
    occ = sim(grid.copy(), 0.0, 1.0, moore_neighborhood, rng, 50)
    assert len(occ) <= 50, f"extinction: expected at most 50 generations, got {len(occ)}"
    assert occ[-1] == 0.0, f"extinction: expected occupancy 0, got {occ[-1]}"

    print("all tests passed")

# growth experiment: run each (label, b, d) case from the lone founder and save to CSV
def growth_experiment(cases, neighbor_fn, n_gens, seed, csv_path, summary_path,
                      plateau_window=100, verbose=True):
    z = len(neighbor_fn(grid, 0, 0))
    results = []
    for k, (label, b, d) in enumerate(cases):
        case_rng = np.random.default_rng(seed + k)
        g = grid.copy()
        if verbose:
            print(f"[{k + 1}/{len(cases)}] {label}: b={b}, d={d}, z={z}, {n_gens} generations")
        t0 = time.time()
        occ = sim(g, b, d, neighbor_fn, case_rng, n_gens, verbose=verbose)
        meanfield = (1 - d / b) ** (1 / z) if d < b else 0.0
        tail = occ[-plateau_window:] if len(occ) == n_gens else np.array([0.0])
        results.append(dict(label=label, b=b, d=d, z=z, occ=occ, final_grid=g,
                            meanfield=meanfield,
                            plateau_mean=float(tail.mean()), plateau_sd=float(tail.std()),
                            extinct_gen=len(occ) if len(occ) < n_gens else None))
        if verbose:
            r = results[-1]
            status = (f"extinct at generation {r['extinct_gen']}" if r["extinct_gen"] is not None
                      else f"plateau {r['plateau_mean']:.3f} +/- {r['plateau_sd']:.3f} "
                           f"(mean-field {meanfield:.3f})")
            print(f"    done in {time.time() - t0:.1f} s: {status}")

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "b", "d", "z", "generation", "occupancy", "cells"])
        for r in results:
            for gen, o in enumerate(r["occ"], start=1):
                w.writerow([r["label"], r["b"], r["d"], r["z"], gen, f"{o:.6f}",
                            int(round(o * grid.size))])
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "b", "d", "z", "meanfield_plateau", "plateau_mean",
                    "plateau_sd", "extinct_generation"])
        for r in results:
            w.writerow([r["label"], r["b"], r["d"], r["z"], f"{r['meanfield']:.4f}",
                        f"{r['plateau_mean']:.4f}", f"{r['plateau_sd']:.4f}",
                        r["extinct_gen"] if r["extinct_gen"] is not None else ""])
    if verbose:
        print(f"saved {csv_path}")
        print(f"saved {summary_path}")
    return results


# plot occupancy vs generation for every case, plus the final grid of the first case
def plot_growth(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    for r in results:
        line, = ax.plot(np.arange(1, len(r["occ"]) + 1), r["occ"], lw=1.2,
                        label=f"{r['label']} (b={r['b']}, d={r['d']})")
        if r["meanfield"] > 0:
            ax.axhline(r["meanfield"], color=line.get_color(), ls=":", lw=1)
    ax.set(xlabel="generation", ylabel="occupancy", ylim=(0, 1.02),
           title="Growth from a single cell (dotted: mean-field plateau)")
    ax.legend(fontsize=8)
    first = results[0]
    axes[1].imshow(first["final_grid"], cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_title(f"final grid: {first['label']}")
    axes[1].set_xticks([]); axes[1].set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


# check: neighborhoods of a corner cell on a small periodic grid
def plot_neighborhoods(path):
    small = np.zeros((10, 10), dtype=int)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    for ax, (title, fn) in zip(axes, [("Moore", moore_neighborhood),
                                      ("von Neumann", von_neumann_neighbors)]):
        img = np.zeros_like(small)
        for p in fn(small, 0, 0):
            img[p] = 1
        img[0, 0] = 2
        ax.imshow(img, cmap="viridis", vmin=0, vmax=2)
        ax.set_title(f"{title}: cell at (0, 0)")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


if __name__ == "__main__":
    run_tests()
    figs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs")
    os.makedirs(figs, exist_ok=True)
    plot_neighborhoods(os.path.join(figs, "neighborhoods.png"))

    data = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    os.makedirs(data, exist_ok=True)
    cases = [("alive", 0.8, 0.2), ("borderline", 0.55, 0.45), ("dying", 0.4, 0.6)]
    results = growth_experiment(cases, moore_neighborhood, n_gens=300, seed=1,
                                csv_path=os.path.join(data, "growth.csv"),
                                summary_path=os.path.join(data, "growth_summary.csv"))
    plot_growth(results, os.path.join(figs, "growth.png"))
