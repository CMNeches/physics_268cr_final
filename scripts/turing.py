#!/usr/bin/env python3

# import packages
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

dx = 1.0


def laplacian(z):
    return (np.roll(z, 1, axis=0) + np.roll(z, -1, axis=0)
            + np.roll(z, 1, axis=1) + np.roll(z, -1, axis=1) - 4 * z) / (dx * dx)


def check_dt(d, dt):
    if dt > dx * dx / (4 * max(1.0, d)):
        raise ValueError(f"dt = {dt} too large for the explicit scheme (need < {dx * dx / (4 * max(1.0, d)):.4g})")


def rd_step(u, v, a, b, d, gamma, dt, source_u=0.0):
    uv2 = u * u * v
    du_dt = gamma * (a - u + uv2) + laplacian(u) + source_u
    dv_dt = gamma * (b - uv2) + d * laplacian(v)
    return u + dt * du_dt, v + dt * dv_dt


def rd_steady(size, a, b, d, gamma, dt, n_steps, rng, noise=0.01):
    check_dt(d, dt)
    u = (a + b) * (1 + noise * rng.standard_normal((size, size)))
    v = b / (a + b) ** 2 * (1 + noise * rng.standard_normal((size, size)))
    for _ in range(n_steps):
        u, v = rd_step(u, v, a, b, d, gamma, dt)
    return u, v


def measured_wavelength(u):
    size = len(u)
    power = np.abs(np.fft.fft2(u - u.mean())) ** 2
    k = np.fft.fftfreq(size) * 2 * np.pi
    kmag = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    bins = np.round(kmag / (2 * np.pi / size)).astype(int)    # shells of width 2 pi / size
    radial = np.bincount(bins.ravel(), power.ravel()) / np.maximum(np.bincount(bins.ravel()), 1)
    peak = np.argmax(radial[1:]) + 1                          # skip k = 0
    return size / peak


def run_tests(a, b, gamma, dt):
    rng = np.random.default_rng(0)
    # no noise: the uniform steady state stays uniform
    u, v = rd_steady(20, a, b, 20.0, gamma, dt, 2000, rng, noise=0.0)
    assert np.allclose(u, a + b) and np.allclose(v, b / (a + b) ** 2), "steady state drifted"
    # below d_c: noise decays
    u, v = rd_steady(40, a, b, 5.0, gamma, dt, 20000, rng)
    assert u.std() < 1e-3, f"noise did not decay below d_c (sd {u.std():.2e})"
    # above d_c: a pattern forms
    u, v = rd_steady(40, a, b, 20.0, gamma, dt, 30000, rng)
    assert u.std() > 0.3, f"no pattern above d_c (sd {u.std():.2e})"
    # a source adds u
    u0 = np.ones((10, 10))
    u1, _ = rd_step(u0, u0, a, b, 20.0, gamma, dt, source_u=1.0)
    u2, _ = rd_step(u0, u0, a, b, 20.0, gamma, dt)
    assert np.allclose(u1 - u2, dt), "source term wrong"
    print("all tests passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", type=float, default=0.1)
    parser.add_argument("--b", type=float, default=0.9)
    parser.add_argument("--d", type=float, default=20.0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--size", type=int, default=80)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    if not args.skip_tests:
        run_tests(args.a, args.b, args.gamma, args.dt)
    u, v = rd_steady(args.size, args.a, args.b, args.d, args.gamma, args.dt, args.steps,
                     np.random.default_rng(args.seed))
    wl = measured_wavelength(u)
    print(f"d = {args.d:g}, gamma = {args.gamma:g}: u in [{u.min():.2f}, {u.max():.2f}], "
          f"sd {u.std():.3f}, measured wavelength {wl:.1f} cells, niche fraction "
          f"{(u > 2.5).mean():.3f}")

    here = os.path.dirname(os.path.abspath(__file__))
    figs = os.path.join(here, "..", "figs")
    os.makedirs(figs, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(u, cmap="magma", origin="lower")
    ax.contour(u > 2.5, levels=[0.5], colors="c", linewidths=0.8)
    fig.colorbar(im, ax=ax, label="activator u")
    ax.set_title(f"Schnakenberg, d = {args.d:g}, gamma = {args.gamma:g}\n"
                 f"measured wavelength {wl:.1f} cells")
    fig.tight_layout()
    path = os.path.join(figs, f"turing_d{args.d:g}_g{args.gamma:g}.png")
    fig.savefig(path, dpi=200)
    print(f"saved {path}")
