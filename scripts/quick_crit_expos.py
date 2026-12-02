#!/usr/bin/env python3

# import packages
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BETA_DP = 0.583


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    lam = np.array([float(r["lam"]) for r in rows])
    rho = np.array([float(r["plateau_mean"]) for r in rows])
    L = int(float(rows[0]["L"]))
    return lam, rho, L


def by_lambda(lam, rho):
    """Mean and sd over seeds at each lambda, using surviving runs only (rho > 0)."""
    out = []
    for v in np.unique(lam):
        r = rho[(lam == v)]
        alive = r[r > 0]
        out.append((v, alive.mean() if len(alive) else 0.0,
                    alive.std(ddof=1) if len(alive) > 1 else np.nan, len(alive), len(r)))
    return out


def fit_beta(table, lc, window, min_alive):
    """Points within the window, skipping lambdas where fewer than min_alive of seeds survive
    (a few survivors do not give a steady-state density)."""
    pts = [(v, m) for v, m, _, na, n in table
           if lc - window <= v < lc and m > 0 and na / n >= min_alive]
    if len(pts) < 3:
        return None, None, pts
    x = np.log(np.array([lc - v for v, _ in pts]))
    y = np.log(np.array([m for _, m in pts]))
    A = np.vstack([x, np.ones_like(x)]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    se = np.sqrt((resid @ resid) / (len(x) - 2) / ((x - x.mean()) ** 2).sum()) \
        if len(x) > 2 else np.nan
    return coef[0], se, pts


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", nargs="+",
                        default=[os.path.join(here, "..", "data", "sweep_fine_L50.csv")])
    parser.add_argument("--lc", type=float, nargs="+", default=[0.98, 0.985],
                        help="trial critical points (d/b)")
    parser.add_argument("--window", type=float, default=0.05,
                        help="use points with lambda_c - window <= lambda < lambda_c")
    parser.add_argument("--min-alive", type=float, default=0.5,
                        help="skip lambdas where fewer than this fraction of seeds survive")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(6, 4.2))
    markers = ["o", "s", "^", "D"]
    for i, path in enumerate(args.csv):
        lam, rho, L = load(path)
        table = by_lambda(lam, rho)
        print(f"\n{os.path.basename(path)} (L = {L})")
        print("  lambda   mean rho (alive)   sd over seeds   alive/runs")
        for v, m, sd, na, n in table:
            print(f"  {v:6.3f}   {m:8.3f}           {sd:8.4f}        {na}/{n}")
        for j, lc in enumerate(args.lc):
            beta, se, pts = fit_beta(table, lc, args.window, args.min_alive)
            if beta is None:
                print(f"  lambda_c = {lc}: fewer than 3 usable points in the window")
                continue
            print(f"  lambda_c = {lc}: beta = {beta:.2f} +/- {se:.2f} "
                  f"({len(pts)} points, lambda {pts[0][0]:.3f}-{pts[-1][0]:.3f})")
            xs = np.array([lc - v for v, _ in pts])
            ys = np.array([m for _, m in pts])
            line, = ax.loglog(xs, ys, markers[j % len(markers)], ms=5,
                              label=f"L={L}, $\\lambda_c$={lc}: $\\beta$={beta:.2f}")
            xx = np.geomspace(xs.min(), xs.max(), 50)
            ax.loglog(xx, ys[0] * (xx / xs[0]) ** beta, "-", color=line.get_color(), lw=1)
    # DP reference slope, anchored at the middle of the plotted range
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xm, ym = np.sqrt(x0 * x1), np.sqrt(y0 * y1)
    xx = np.geomspace(x0, x1, 50)
    ax.loglog(xx, ym * (xx / xm) ** BETA_DP, "k--", lw=1,
              label=f"DP slope $\\beta$ = {BETA_DP}")
    ax.set(xlabel=r"$\lambda_c - \lambda$  ($\lambda = d/b$)", ylabel=r"$\rho$",
           title="Order-parameter exponent: rough fit")
    ax.legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(here, "..", "figs", "beta_fit.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f"\nsaved {out}")
