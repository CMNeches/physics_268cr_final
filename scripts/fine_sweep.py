#!/usr/bin/env python3

#import packages
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from growth import sim, moore_neighborhood, von_neumann_neighbors

def sweep(lambda_vals, seeds, n_gens, window, l):
    results = []
    for lam in lambda_vals:
        for seed in seeds:
            b = 1 / (1 + lam)
            d = lam / (1 + lam)
            grid = np.ones((l, l), dtype=int)
            rng = np.random.default_rng(seed)
            occ = sim(grid, b, d, moore_neighborhood, rng, n_gens)
            if len(occ) < n_gens:
                plateau_mean, plateau_sd, extinct_gen = 0.0, 0.0, len(occ)
            else:
                plateau_mean = float(occ[-window:].mean())
                plateau_sd = float(occ[-window:].std())
                extinct_gen = None
            results.append({"lam": lam, "b": b, "d": d, "z": len(moore_neighborhood(grid, 0, 0)),
                            "L": l, "seed": seed, "plateau_mean": plateau_mean,
                            "plateau_sd": plateau_sd, "extinct_gen": extinct_gen})
            status = (f"extinct at gen {extinct_gen}" if extinct_gen is not None
                      else f"plateau {plateau_mean:.3f} +/- {plateau_sd:.3f}")
            print(f"lambda {lam:5.3f} | seed {seed} | L {l} | {status}", flush=True)
    return results


# save and plot
def save_sweep_csv(results, path):
    fields = ["lam", "b", "d", "z", "L", "seed", "plateau_mean", "plateau_sd", "extinct_gen"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: "" if r.get(k) is None else r[k] for k in fields})
    print(f"saved {path}")


def plot_sweep(results, path):
    lams = np.array([r["lam"] for r in results])
    rho = np.array([r["plateau_mean"] for r in results])
    z, L = results[0]["z"], results[0]["L"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(lams, rho, "o", color="gray", alpha=0.4, ms=4, label="single runs")
    ul = np.unique(lams)
    means = np.array([rho[lams == v].mean() for v in ul])
    sds = np.array([rho[lams == v].std() for v in ul])
    ax.errorbar(ul, means, yerr=sds, fmt="-o", color="C0", capsize=3,
                label=f"mean over seeds (L={L})")
    x = np.linspace(ul.min(), max(ul.max(), 1.0), 400)
    ax.plot(x, np.where(x < 1, np.clip(1 - x, 0, None) ** (1 / z), 0), "k--", lw=1,
            label=f"mean-field, z={z}")
    ax.axvline(1.0, color="k", ls=":", lw=0.8)
    ax.set(xlabel=r"$\lambda = d/b$", ylabel=r"steady-state occupancy $\rho$",
           title="Absorbing-state transition", ylim=(-0.02, 1.02))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fine", action="store_true", help="fine pass near the transition")
    parser.add_argument("--L", type=int, default=30, help="grid size")
    args = parser.parse_args()

    if args.fine:
        lambda_vals = [round(0.90 + 0.01 * k, 2) for k in range(11)]
        n_gens, window, name = 3000, 1000, "sweep_fine"
    else:
        lambda_vals = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
        n_gens, window, name = 1000, 300, "sweep"
    seeds = [0, 1, 2, 3, 4]
    if args.L != 30:
        name += f"_L{args.L}"

    os.makedirs("../data", exist_ok=True)
    os.makedirs("../figs", exist_ok=True)
    print(f"{name}: {len(lambda_vals)} lambda values x {len(seeds)} seeds, "
          f"L={args.L}, {n_gens} generations, averaging last {window}", flush=True)
    results = sweep(lambda_vals, seeds, n_gens, window, args.L)
    save_sweep_csv(results, f"../data/{name}.csv")
    plot_sweep(results, f"../figs/{name}.png")
