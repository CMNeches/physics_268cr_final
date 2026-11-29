#!/usr/bin/env python3

# import packages
import numpy as np

rng = np.random.default_rng(0)

# make 2d grid
l = 50
grid = np.zeros((l, l), dtype=int)

# set a random starting site to 1
row, col = rng.integers(l), rng.integers(l)
grid[row, col] = 1


# von neumann neighborhood
def von_neumann_neighbors():
    return [(-1, 0), (1, 0), (0, -1), (0, 1)]


# moore neighborhood
def moore_neighborhood(grid, row, col):
    # Dimensions
    rmax, cmax = grid.shape
    # Offsets for Moore neighborhood
    offsets = [(-1, -1), (-1, 0), (-1, 1),
               (0, -1),           (0, 1),
               (1, -1),  (1, 0),  (1, 1)]

    count = 0
    for dr, dc in offsets:
        nr, nc = row + dr, col + dc
        # Check bounds
        if 0 <= nr < rmax and 0 <= nc < cmax:
            if grid[nr, nc] == 1:
                count += 1
    return count


def next_generation(grid, rule, neighbors):
    rows, cols = grid.shape
    new_grid = np.zeros_like(grid)
    for i in range(rows):
        for j in range(cols):
            neighbor_states = [grid[i + dr, j + dc] for dr, dc in neighbors
                               if 0 <= i + dr < rows and 0 <= j + dc < cols]
            # Example rule: majority of neighbors alive → live
            if sum(neighbor_states) > len(neighbor_states) / 2:
                new_grid[i, j] = 1
    return new_grid


# Example run
example_grid = (rng.random((10, 10)) < 0.3).astype(int)
for _ in range(5):
    example_grid = next_generation(example_grid, None, von_neumann_neighbors())
