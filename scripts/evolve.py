#!usr/bin/env/python3

#import packages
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
occ = np.ones((l,l), dtype=int)
traits = np.full((l, l), b0, dtype=float)

# checks
print(traits.shape, traits.dtype, traits.mean())
print((traits[occ == 1] == b0).all())

# evolve a step
def micro_step_evo(grid, traits, d, b0, mu, sigma, b_max, neighbor_fn, rng, neutral=False):
    # find occupied site
    for i,j in (l,l):
        if occ[i,j] == [1,1]:
        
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

# simulate the step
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
