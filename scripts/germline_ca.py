#!usr/bin/env python3
# import packages
import argparse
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
d = 0.002          # background death, any cell
b = 0.5            # division probability
diff_speed = 0.03  # differentiation speed
x_div = 0.25       # progenitors divide only while x < x_div
x0 = 0.05          # x of a new progenitor
d_t = 0.05         # terminal-cell death
p_s = 0.5          # stem self-renewal
niche_rad = 5
B = 6              # number of times a progenitor cell can divide
dev_end = 300      # generations counted as development (tissue reaches homeostasis by ~200)

# phenotypes
ARREST = 1         # differentiation slowed to diff_speed * the cancer's arrest_factor
IMMORTAL = 2       # replicative budget ignored
SELF_RENEW = 4     # stem daughters stay stem with probability p_s_high
PROLIF = 8         # division probability multiplied by prolif_factor
NICHE_ESCAPE = 16  # stem cells keep stemness outside the niche
MUTATOR = 32       # genomic instability: drivers of the cancer's mutator_kinds arise
                   # mutator_factor x faster in this cell's daughters
EFFECT_NAMES = {ARREST: "ARREST", IMMORTAL: "IMMORTAL", SELF_RENEW: "SELF_RENEW",
                PROLIF: "PROLIF", NICHE_ESCAPE: "NICHE_ESCAPE", MUTATOR: "MUTATOR"}

arrest_factor = 0.05   # default, used if a cancer does not set its own
p_s_high = 0.9
prolif_factor = 1.5
mutator_factor = 20.0   # instability strength; explore 1, 5, 20

# specific cancer times
INF = 10 ** 9

# Rates are per daughter per division, SCALED UP from real values (~1e-7 to 1e-6 per gene
# per division) so that tumors occur in a ~400-cell tissue. Only the RATIOS between event
# types are meant to be realistic; report results as comparisons, not absolute incidences.
MU = 1e-3          # point mutation inactivating / activating one gene
LOH = 10 * MU      # loss of heterozygosity (second hit): much more frequent than point mutation
AMP = 0.5 * MU     # focal amplification (assumption)
FUSION = 0.1 * MU  # specific chromosomal translocation creating a fusion gene (assumption)

# arrest_factor per cancer: how much differentiation an ARREST cell retains.
#   0.0  = complete block: arrested cells never mature (tumors persist)
#   >0   = partial block: arrested cells eventually mature and die (lesions can regress)
# carrier: driver names that define a premalignant carrier clone (counted at dev_end)
CANCERS = {
    "retinoblastoma": dict(
        drivers=[
            dict(name="RB1_mut", rate=MU, window=(0, dev_end), compartment="any", kind="point"),
            dict(name="RB1_LOH", rate=LOH, window=(0, dev_end), compartment="any", kind="loh",
                 requires="RB1_mut"),     # LOH only matters once one allele is already mutant
            dict(name="MYCN", rate=AMP, window=(0, INF), compartment="any", kind="amp"),
        ],
        rules=[({"RB1_mut", "RB1_LOH"}, ARREST | IMMORTAL),
               ({"MYCN"}, PROLIF)],
        germline=["RB1_mut"],              # hereditary retinoblastoma (Knudson 1971)
        arrest_factor=0.0,   # biallelic RB1 loss: retinoblasts cannot exit the cell cycle
        carrier=[],
    ),
    "neuroblastoma": dict(
        drivers=[
            dict(name="MYCN", rate=AMP, window=(0, dev_end), compartment="any", kind="amp"),
            dict(name="ALK", rate=MU, window=(0, INF), compartment="any", kind="point"),
            dict(name="TERT", rate=MU, window=(0, INF), compartment="any", kind="point"),
            dict(name="ATRX", rate=MU, window=(0, INF), compartment="any", kind="point"),
        ],
        rules=[({"MYCN"}, ARREST | PROLIF),
               ({"ALK"}, PROLIF),
               ({"TERT"}, IMMORTAL),      # telomerase activation
               ({"ATRX"}, IMMORTAL)],     # alternative lengthening of telomeres
        germline=["ALK"],                  # familial neuroblastoma (Mosse et al. 2008)
        arrest_factor=0.05,  # partial: neuroblastic lesions can mature or regress spontaneously
        carrier=["MYCN"],    # in-situ lesions
    ),
    "ewing": dict(
        drivers=[
            dict(name="EWSR1-FLI1", rate=FUSION, window=(0, INF), compartment="progenitor",
                 kind="fusion"),
            dict(name="STAG2", rate=MU, window=(0, INF), compartment="any", kind="point"),
            dict(name="CDKN2A", rate=MU, window=(0, INF), compartment="any", kind="point"),
            dict(name="DNA_REPAIR", rate=0.0, window=(0, INF), compartment="any", kind="point"),
        ],
        rules=[({"EWSR1-FLI1"}, ARREST | PROLIF | IMMORTAL),
               ({"STAG2"}, PROLIF),
               ({"CDKN2A"}, IMMORTAL),
               ({"DNA_REPAIR"}, MUTATOR)],
        germline=["DNA_REPAIR"],           # germline DNA-repair variants (Brohl et al. 2017)
        # HYPOTHESIS: a DNA-repair defect also raises the rate of translocations (the fusion)
        mutator_kinds={"point", "fusion"},
        arrest_factor=0.0,   # fusion reprograms the cell of origin; no spontaneous maturation
        carrier=[],
    ),
    "rhabdomyosarcoma": dict(
        drivers=[
            dict(name="PAX3-FOXO1", rate=FUSION, window=(0, INF), compartment="progenitor",
                 kind="fusion"),
            dict(name="RAS", rate=MU, window=(0, INF), compartment="any", kind="point"),
            dict(name="TP53", rate=MU, window=(0, INF), compartment="any", kind="point"),
            dict(name="MYO_BLOCK", rate=MU, window=(0, INF), compartment="stem", kind="point"),
        ],
        rules=[({"PAX3-FOXO1"}, ARREST | PROLIF | IMMORTAL),   # fusion-positive route
               ({"RAS"}, PROLIF),                              # fusion-negative route ...
               ({"TP53"}, IMMORTAL | MUTATOR),                 # p53 loss: genomic instability
               ({"MYO_BLOCK"}, ARREST | NICHE_ESCAPE)],
        germline=["TP53"],                 # Li-Fraumeni syndrome
        mutator_kinds={"point"},
        arrest_factor=0.0,   # myogenic differentiation block is maintained in RMS
        carrier=[],
    ),
    "b_all": dict(
        drivers=[
            dict(name="ETV6-RUNX1", rate=FUSION, window=(0, dev_end), compartment="any",
                 kind="fusion"),
            dict(name="CDKN2A", rate=MU, window=(0, INF), compartment="any", kind="point"),
            dict(name="PAX5", rate=MU, window=(0, INF), compartment="any", kind="point"),
        ],
        rules=[({"ETV6-RUNX1"}, ARREST | SELF_RENEW),   # preleukemic clone
               ({"CDKN2A"}, IMMORTAL),
               ({"PAX5"}, PROLIF)],
        germline=["PAX5"],                 # familial pre-B ALL (Shah et al. 2013)
        arrest_factor=0.0,   # preleukemic clone persists covertly for years
        carrier=["ETV6-RUNX1"],
    ),
}


def driver_bit(cancer, name):
    names = [dr["name"] for dr in cancer["drivers"]]
    return 1 << names.index(name)


def mask(cancer, names):
    m = 0
    for name in names:
        m |= driver_bit(cancer, name)
    return m


def phenotype(cancer, genotype):
    effects = 0
    for names, rule_effects in cancer["rules"]:
        required = 0
        for name in names:
            required |= driver_bit(cancer, name)
        if (genotype & required) == required:
            effects |= rule_effects
    return effects


def build_table(cancer):
    return [phenotype(cancer, g) for g in range(2 ** len(cancer["drivers"]))]


def genotype_name(cancer, genotype):
    names = [dr["name"] for k, dr in enumerate(cancer["drivers"]) if genotype & (1 << k)]
    return "+".join(names) if names else "none"


# ---------------------------------------------------------------- state
def make_niche(size, radius):
    i, j = np.indices((size, size))
    return (i - size / 2 + 0.5) ** 2 + (j - size / 2 + 0.5) ** 2 <= radius ** 2


def make_tissue(size, rng, cancer, hereditary=False, n_founders=3):
    niche = make_niche(size, niche_rad)
    grid = np.zeros((size, size), dtype=int)
    x = np.zeros((size, size), dtype=float)
    budget = np.zeros((size, size), dtype=int)
    genotype = np.zeros((size, size), dtype=int)
    sites = np.argwhere(niche)
    germ = 0
    if hereditary:
        for mut in cancer["germline"]:
            germ |= driver_bit(cancer, mut)
    for r, c in sites[rng.choice(len(sites), n_founders, replace=False)]:
        grid[r, c] = 1
        genotype[r, c] = germ
    return grid, x, budget, genotype, niche


def kill(grid, x, budget, genotype, r, c):
    grid[r, c] = 0
    x[r, c] = 0
    budget[r, c] = 0
    genotype[r, c] = 0


# dynamics
def acquire_drivers(cancer, genotype, gen, parent_is_stem, rng, parent_ph=0):
    boost = mutator_factor if parent_ph & MUTATOR else 1.0
    for k, driver in enumerate(cancer["drivers"]):
        bit = 1 << k
        t0, t1 = driver["window"]
        comp = driver["compartment"]
        in_window = t0 <= gen < t1
        in_compartment = (comp == "any" or (comp == "stem" and parent_is_stem)
                          or (comp == "progenitor" and not parent_is_stem))
        needs = driver.get("requires")
        has_requirement = needs is None or (genotype & driver_bit(cancer, needs))
        kinds = cancer.get("mutator_kinds", {"point"})
        rate = driver["rate"] * (boost if driver.get("kind") in kinds else 1.0)
        if in_window and in_compartment and has_requirement and rng.random() < rate:
            genotype |= bit
    return genotype


def place_daughter(grid, x, budget, genotype, r, c, cancer, gen, neighbor_fn, rng, ph=0):
    empties = find_empty_neighbors(grid, r, c, neighbor_fn)
    if not empties:
        return None
    daughter = empties[rng.integers(len(empties))]
    grid[daughter] = 1
    genotype[daughter] = acquire_drivers(cancer, int(genotype[r, c]), gen, x[r, c] == 0, rng, ph)
    return daughter


def micro_step(grid, x, budget, genotype, niche, cancer, table, gen, neighbor_fn, rng):
    occupied = np.argwhere(grid == 1)
    if len(occupied) == 0:
        return "none"
    r, c = occupied[rng.integers(len(occupied))]
    ph = table[genotype[r, c]]

    # base death (any cell)
    if rng.random() < d:
        kill(grid, x, budget, genotype, r, c)
        return "die"

    # terminal branch
    if x[r, c] >= 1:
        if rng.random() < d_t:
            kill(grid, x, budget, genotype, r, c)
            return "die"
        return "none"

    b_eff = min(b * (prolif_factor if ph & PROLIF else 1.0), 1.0)

    # stem branch
    if x[r, c] == 0:
        if not niche[r, c] and not (ph & NICHE_ESCAPE):
            x[r, c] = x0
            budget[r, c] = B
            return "exit_niche"
        if rng.random() < b_eff:
            daughter = place_daughter(grid, x, budget, genotype, r, c, cancer, gen, neighbor_fn, rng, ph)
            if daughter is None:
                return "blocked"
            stays_stem = niche[daughter] or (ph & NICHE_ESCAPE)
            renew = p_s_high if ph & SELF_RENEW else p_s
            if stays_stem and rng.random() < renew:
                x[daughter] = 0.0
                budget[daughter] = 0
            else:
                x[daughter] = x0
                budget[daughter] = B
            return "divide"
        return "none"

    # progenitor branch: divide while young and within budget, then differentiate
    label = "none"
    can_divide = x[r, c] < x_div and (budget[r, c] > 0 or ph & IMMORTAL)
    if can_divide and rng.random() < b_eff:
        daughter = place_daughter(grid, x, budget, genotype, r, c, cancer, gen, neighbor_fn, rng, ph)
        if daughter is None:
            label = "blocked"
        else:
            budget[r, c] = max(budget[r, c] - 1, 0)
            x[daughter] = x[r, c]
            budget[daughter] = budget[r, c]
            label = "divide"
    slow = cancer.get("arrest_factor", arrest_factor) if ph & ARREST else 1.0
    x[r, c] = min(x[r, c] + diff_speed * slow, 1.0)
    return label


def counts(grid, x, genotype, niche, germ=0, carrier_mask=0):
    alive = grid == 1
    somatic = (genotype & ~germ) > 0
    out = dict(cells=int(alive.sum()),
               stem=int((alive & (x == 0)).sum()),
               progenitor=int((alive & (x > 0) & (x < 1)).sum()),
               terminal=int((alive & (x >= 1)).sum()),
               outside_niche_stem=int((alive & (x == 0) & ~niche).sum()),
               normal=int((alive & ~somatic).sum()),
               mutant=int((alive & somatic).sum()))
    out["carrier"] = (int((alive & ((genotype & carrier_mask) == carrier_mask)).sum())
                      if carrier_mask else 0)
    return out


def sim(cancer, hereditary, seed, n_gens, size=l, neighbor_fn=moore_neighborhood,
        verbose=False, report_every=100):
    rng = np.random.default_rng(seed)
    grid, x, budget, genotype, niche = make_tissue(size, rng, cancer, hereditary)
    table = build_table(cancer)
    germ = mask(cancer, cancer["germline"]) if hereditary else 0
    carrier_mask = mask(cancer, cancer.get("carrier", []))
    hist = []
    t0 = time.time()
    for gen in range(n_gens):
        n = grid.sum()
        if n == 0:
            break
        for _ in range(n):
            micro_step(grid, x, budget, genotype, niche, cancer, table, gen, neighbor_fn, rng)
        hist.append(counts(grid, x, genotype, niche, germ, carrier_mask))
        if verbose and ((gen + 1) % report_every == 0 or gen + 1 == n_gens):
            h = hist[-1]
            print(f"    gen {gen + 1:5d}/{n_gens} | cells {h['cells']:5d} | stem {h['stem']:4d} | "
                  f"prog {h['progenitor']:5d} | term {h['terminal']:5d} | "
                  f"mutant {h['mutant']:5d} | {time.time() - t0:6.1f} s", flush=True)
    final_genotypes = genotype[grid == 1]
    return hist, final_genotypes, (grid, x, genotype, niche)


# ---------------------------------------------------------------- analysis
def detect_tumor(hist, threshold):
    cells = [h["cells"] for h in hist]
    if not cells or cells[-1] < threshold:
        return False, None
    t = len(cells) - 1
    while t > 0 and cells[t - 1] >= threshold:
        t -= 1
    return True, t + 1


def detect_lesion(hist, threshold):
    """Ever above threshold (a lesion, persistent or not). Returns (bool, first generation)."""
    for t, h in enumerate(hist):
        if h["cells"] >= threshold:
            return True, t + 1
    return False, None


def dominant_genotype(final_genotypes):
    g = final_genotypes[final_genotypes > 0]
    if len(g) == 0:
        return 0
    values, n = np.unique(g, return_counts=True)
    return int(values[np.argmax(n)])


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return p, max(centre - half, 0.0), min(centre + half, 1.0)


# ---------------------------------------------------------------- tests
def with_rates(cancer, factor=None, overrides=None):
    """Copy of a cancer with every driver rate multiplied by `factor`, and/or
    individual rates replaced via overrides = {driver name: rate}."""
    new = dict(cancer)
    new["drivers"] = []
    for dr in cancer["drivers"]:
        dr = dict(dr)
        if factor is not None:
            dr["rate"] *= factor
        if overrides and dr["name"] in overrides:
            dr["rate"] = overrides[dr["name"]]
        new["drivers"].append(dr)
    return new


def run_tests():
    rng = np.random.default_rng(0)
    rb = CANCERS["retinoblastoma"]
    size = 20
    empty_niche = np.zeros((size, size), dtype=bool)

    def lone_cell(xval, bud, geno):
        g = np.zeros((size, size), dtype=int)
        xx = np.zeros((size, size), dtype=float)
        bb = np.zeros((size, size), dtype=int)
        gg = np.zeros((size, size), dtype=int)
        g[10, 10], xx[10, 10], bb[10, 10], gg[10, 10] = 1, xval, bud, geno
        return g, xx, bb, gg

    # genotype -> phenotype: one RB1 hit does nothing, both give ARREST | IMMORTAL
    table = build_table(rb)
    assert table == [0, 0, 0, 3, 8, 8, 8, 11], f"retinoblastoma table: got {table}"

    # kill clears every array
    g, xx, bb, gg = lone_cell(0.3, 4, 3)
    kill(g, xx, bb, gg, 10, 10)
    assert g[10, 10] == xx[10, 10] == bb[10, 10] == gg[10, 10] == 0, "kill left state behind"

    # germline drivers in every founder for hereditary runs, none for sporadic
    g, _, _, gg, _ = make_tissue(40, rng, rb, hereditary=True)
    assert np.all(gg[g == 1] == driver_bit(rb, "RB1_mut")), "hereditary founders lack germline"
    g, _, _, gg, _ = make_tissue(40, rng, rb, hereditary=False)
    assert np.all(gg[g == 1] == 0), "sporadic founders carry drivers"

    # time window: development-only drivers never appear after dev_end
    always = with_rates(rb, overrides={"RB1_mut": 1.0, "RB1_LOH": 1.0, "MYCN": 1.0})
    geno = acquire_drivers(always, 0, dev_end, False, rng)
    assert not geno & driver_bit(rb, "RB1_mut"), "RB1_mut appeared after dev_end"
    assert not geno & driver_bit(rb, "RB1_LOH"), "RB1_LOH appeared after dev_end"
    assert geno & driver_bit(rb, "MYCN"), "MYCN (no window) failed to appear"

    # requires: LOH never appears without the first RB1 hit
    loh_only = with_rates(rb, overrides={"RB1_mut": 0.0, "RB1_LOH": 1.0, "MYCN": 0.0})
    for _ in range(200):
        geno = acquire_drivers(loh_only, 0, 0, False, rng)
        assert not geno & driver_bit(rb, "RB1_LOH"), "RB1_LOH appeared without RB1_mut"
    geno = acquire_drivers(loh_only, driver_bit(rb, "RB1_mut"), 0, False, rng)
    assert geno & driver_bit(rb, "RB1_LOH"), "RB1_LOH failed to appear after RB1_mut"

    # compartment: the Ewing fusion arises only in progenitor daughters
    ew = with_rates(CANCERS["ewing"], overrides={"EWSR1-FLI1": 1.0, "STAG2": 0.0, "CDKN2A": 0.0})
    fusion = driver_bit(ew, "EWSR1-FLI1")
    assert not acquire_drivers(ew, 0, 0, True, rng) & fusion, "fusion arose in a stem daughter"
    assert acquire_drivers(ew, 0, 0, False, rng) & fusion, "fusion failed in a progenitor daughter"

    # replicative budget: a young progenitor with budget 0 never divides ...
    plain = build_table(rb)
    g, xx, bb, gg = lone_cell(0.06, 0, 0)
    for _ in range(300):
        micro_step(g, xx, bb, gg, empty_niche, rb, plain, 0, moore_neighborhood, rng)
        xx[10, 10] = min(xx[10, 10], 0.06)          # hold it young so only the budget limits it
        if g[10, 10] == 0:
            break
    assert g.sum() <= 1, f"budget 0: progenitor divided ({g.sum()} cells)"

    # ... unless it is IMMORTAL (RB1_mut + RB1_LOH gives ARREST | IMMORTAL)
    divided = False
    for trial in range(20):
        g, xx, bb, gg = lone_cell(0.06, 0, 3)
        for _ in range(50):
            micro_step(g, xx, bb, gg, empty_niche, rb, plain, 0, moore_neighborhood, rng)
            if g.sum() >= 2:
                divided = True
                break
        if divided:
            break
    assert divided, "IMMORTAL progenitor with budget 0 never divided"

    # arrest strength: complete block (RB) freezes x, partial block (NB) lets it creep up
    nb = CANCERS["neuroblastoma"]
    for cancer, geno, should_move in [(rb, 3, False), (nb, driver_bit(nb, "MYCN"), True)]:
        tab = build_table(cancer)
        g, xx, bb, gg = lone_cell(0.5, 0, geno)
        micro_step(g, xx, bb, gg, empty_niche, cancer, tab, 0, moore_neighborhood, rng)
        if g[10, 10] == 1:
            assert (xx[10, 10] > 0.5) == should_move, \
                f"arrest_factor: x went 0.5 -> {xx[10, 10]}, expected moved={should_move}"

    # niche: a normal stem cell outside the niche becomes a progenitor;
    # a NICHE_ESCAPE stem cell (RMS MYO_BLOCK) stays a stem cell
    rms = CANCERS["rhabdomyosarcoma"]
    rms_table = build_table(rms)
    escape = driver_bit(rms, "MYO_BLOCK")
    for geno, should_stay_stem in [(0, False), (escape, True)]:
        for _ in range(50):
            g, xx, bb, gg = lone_cell(0.0, 0, geno)
            micro_step(g, xx, bb, gg, empty_niche, rms, rms_table, 0, moore_neighborhood, rng)
            if g[10, 10] == 1:                       # skip the rare background death
                break
        assert (xx[10, 10] == 0) == should_stay_stem, \
            f"niche escape={bool(geno)}: x is {xx[10, 10]}, expected stem={should_stay_stem}"

    # tumor detection on made-up data
    fake = [{"cells": c} for c in [400, 700, 300, 650, 700, 800]]
    assert detect_tumor(fake, 600) == (True, 4), f"detect_tumor: got {detect_tumor(fake, 600)}"
    assert detect_tumor(fake[:3], 600) == (False, None), "detect_tumor: false positive"
    assert detect_tumor([], 600) == (False, None), "detect_tumor: empty history"
    assert detect_lesion(fake[:3], 600) == (True, 2), "detect_lesion: missed a regressed lesion"

    # homeostasis: with every driver rate 0, the tissue grows, then holds a steady size
    hist, final, _ = sim(with_rates(rb, factor=0.0), False, 0, 400)
    cells = np.array([h["cells"] for h in hist])
    late = cells[-200:]
    assert len(cells) == 400, "no-mutation tissue went extinct"
    assert np.all(final == 0), "drivers appeared with all rates 0"
    assert 100 < late.mean() < 600, f"homeostatic size {late.mean():.0f} outside 100-600"
    assert late.std() / late.mean() < 0.2, f"tissue size not steady (CV {late.std() / late.mean():.2f})"

    print("all tests passed")


# ---------------------------------------------------------------- experiment
def cancer_experiment(names, seeds, n_gens, threshold, csv_path, size=l, verbose=True):
    """For each cancer: sporadic runs, plus hereditary runs if it has a germline driver."""
    results = []
    runs = [(name, cond, seed) for name in names
            for cond in (["sporadic", "hereditary"] if CANCERS[name]["germline"] else ["sporadic"])
            for seed in seeds]
    t_all = time.time()
    for k, (name, cond, seed) in enumerate(runs):
        cancer = CANCERS[name]
        t0 = time.time()
        hist, final_genotypes, (grid, x, genotype, niche) = sim(
            cancer, cond == "hereditary", seed, n_gens, size=size)
        tumor, t_detect = detect_tumor(hist, threshold)
        lesion, t_lesion = detect_lesion(hist, threshold)
        germ = mask(cancer, cancer["germline"]) if cond == "hereditary" else 0
        dom = dominant_genotype(final_genotypes & ~germ) if tumor else 0
        h_dev = hist[min(dev_end, len(hist)) - 1] if hist else None
        results.append(dict(
            cancer=name, condition=cond, seed=seed,
            tumor=tumor, t_detect=t_detect, lesion=lesion, t_lesion=t_lesion,
            regressed=lesion and not tumor,
            genotype=genotype_name(cancer, dom), n_somatic=bin(dom).count("1"),
            carrier_at_dev=bool(h_dev and h_dev["carrier"] > 0),
            hist={key: np.array([h[key] for h in hist]) for key in hist[0]} if hist else {},
            final_grid=grid.copy(), final_genotype=genotype.copy(), final_x=x.copy()))
        if verbose:
            if tumor:
                status = f"TUMOR at gen {t_detect} ({genotype_name(cancer, dom)})"
            elif lesion:
                status = f"lesion at gen {t_lesion}, regressed"
            else:
                status = "no tumor"
            print(f"[{k + 1}/{len(runs)}] {name:16s} {cond:10s} seed {seed:2d}: {status} "
                  f"| {time.time() - t0:5.1f} s (total {time.time() - t_all:6.0f} s)", flush=True)

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cancer", "condition", "seed", "tumor", "t_detect", "lesion", "t_lesion",
                    "regressed", "tumor_genotype", "n_somatic_drivers", "carrier_at_dev_end",
                    "final_cells", "n_gens", "threshold"])
        for r in results:
            cells = r["hist"].get("cells", [0])
            w.writerow([r["cancer"], r["condition"], r["seed"], int(r["tumor"]),
                        r["t_detect"] or "", int(r["lesion"]), r["t_lesion"] or "",
                        int(r["regressed"]), r["genotype"] if r["tumor"] else "",
                        r["n_somatic"] if r["tumor"] else "", int(r["carrier_at_dev"]),
                        cells[-1], n_gens, threshold])
    if verbose:
        print(f"saved {csv_path}")
    return results


def summary_rows(results):
    rows = []
    for name in dict.fromkeys(r["cancer"] for r in results):
        for cond in ["sporadic", "hereditary"]:
            rs = [r for r in results if r["cancer"] == name and r["condition"] == cond]
            if not rs:
                continue
            tum = [r for r in rs if r["tumor"]]
            p, lo, hi = wilson(len(tum), len(rs))
            carriers = [r for r in rs if r["carrier_at_dev"]]
            geno = {}
            for r in tum:
                geno[r["genotype"]] = geno.get(r["genotype"], 0) + 1
            rows.append(dict(
                cancer=name, condition=cond, n=len(rs), tumors=len(tum),
                p_tumor=p, ci_low=lo, ci_high=hi,
                lesions=sum(r["lesion"] for r in rs), regressed=sum(r["regressed"] for r in rs),
                median_t=float(np.median([r["t_detect"] for r in tum])) if tum else None,
                mean_somatic=float(np.mean([r["n_somatic"] for r in tum])) if tum else None,
                carriers=len(carriers),
                p_tumor_given_carrier=(np.mean([r["tumor"] for r in carriers]) if carriers else None),
                genotypes=geno))
    return rows


def summarize(results, csv_path):
    rows = summary_rows(results)
    print(f"\n{'cancer':17s} {'cond':10s} {'tumors':>7s} {'95% CI':>13s} {'regr':>5s} "
          f"{'med t':>6s} {'drivers':>7s} {'carriers':>9s}  tumor genotypes")
    for s in rows:
        med = f"{s['median_t']:.0f}" if s["median_t"] is not None else "-"
        drv = f"{s['mean_somatic']:.1f}" if s["mean_somatic"] is not None else "-"
        car = (f"{s['carriers']}/{s['n']}" if CANCERS[s["cancer"]].get("carrier") else "-")
        gs = ", ".join(f"{g}: {n}" for g, n in sorted(s["genotypes"].items(), key=lambda x: -x[1]))
        print(f"{s['cancer']:17s} {s['condition']:10s} {s['tumors']:3d}/{s['n']:<3d} "
              f"[{s['ci_low']:.2f}, {s['ci_high']:.2f}] {s['regressed']:5d} {med:>6s} {drv:>7s} "
              f"{car:>9s}  {gs or '-'}")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cancer", "condition", "n", "tumors", "p_tumor", "ci_low", "ci_high",
                    "lesions", "regressed", "median_t_detect", "mean_somatic_drivers",
                    "carriers_at_dev_end", "p_tumor_given_carrier", "tumor_genotypes"])
        for s in rows:
            w.writerow([s["cancer"], s["condition"], s["n"], s["tumors"], f"{s['p_tumor']:.3f}",
                        f"{s['ci_low']:.3f}", f"{s['ci_high']:.3f}", s["lesions"], s["regressed"],
                        s["median_t"] if s["median_t"] is not None else "",
                        s["mean_somatic"] if s["mean_somatic"] is not None else "",
                        s["carriers"] if CANCERS[s["cancer"]].get("carrier") else "",
                        s["p_tumor_given_carrier"] if s["p_tumor_given_carrier"] is not None else "",
                        "; ".join(f"{g}: {n}" for g, n in s["genotypes"].items())])
    print(f"saved {csv_path}")
    return rows


# ---------------------------------------------------------------- figures
COND_COLORS = {"sporadic": "#d62728", "hereditary": "#1f77b4"}
TYPE_COLORS = {"stem": "#2ca02c", "progenitor": "#ff7f0e", "terminal": "#9467bd"}


def title_of(name):
    return {"b_all": "B-ALL", "ewing": "Ewing sarcoma"}.get(name, name.replace("_", " ").capitalize())


def _incidence(ax, rs, key_t, n_gens, color, label, ls="-"):
    times = np.sort([r[key_t] for r in rs if r[key_t] is not None])
    frac = np.arange(1, len(times) + 1) / len(rs) if rs else np.array([])
    ax.step(np.r_[0, times, n_gens], np.r_[0, frac, frac[-1] if len(frac) else 0],
            where="post", color=color, ls=ls, label=label)


def plot_cancer_detail(name, results, path, n_gens, threshold):
    """Six panels for one cancer."""
    cancer = CANCERS[name]
    rs_all = [r for r in results if r["cancer"] == name]
    conds = [c for c in ["sporadic", "hereditary"] if any(r["condition"] == c for r in rs_all)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))

    # (a) tissue size trajectories
    ax = axes[0, 0]
    for r in rs_all:
        ax.plot(r["hist"]["cells"], color=COND_COLORS[r["condition"]], lw=0.7, alpha=0.5)
    ax.axhline(threshold, color="k", ls=":", lw=0.8)
    ax.axvspan(0, dev_end, color="orange", alpha=0.12)
    ax.set(xlabel="generation", ylabel="cells", title="(a) Tissue size, every run")
    for c in conds:
        ax.plot([], [], color=COND_COLORS[c], label=c)
    ax.legend(fontsize=8)

    # (b) cumulative incidence: persistent tumors (solid) and any lesion (dashed)
    ax = axes[0, 1]
    for c in conds:
        rs = [r for r in rs_all if r["condition"] == c]
        _incidence(ax, rs, "t_detect", n_gens, COND_COLORS[c],
                   f"{c}: tumor {sum(r['tumor'] for r in rs)}/{len(rs)}")
        _incidence(ax, rs, "t_lesion", n_gens, COND_COLORS[c],
                   f"{c}: any lesion {sum(r['lesion'] for r in rs)}/{len(rs)}", ls="--")
    ax.axvspan(0, dev_end, color="orange", alpha=0.12)
    ax.set(xlim=(0, n_gens), ylim=(0, 1.02), xlabel="generation", ylabel="cumulative fraction",
           title="(b) Incidence (solid: persistent tumor, dashed: any lesion)")
    ax.legend(fontsize=7, loc="upper left")

    # (c) mutant cells over time (mean and range across seeds)
    ax = axes[0, 2]
    for c in conds:
        rs = [r for r in rs_all if r["condition"] == c and len(r["hist"].get("mutant", []))]
        if not rs:
            continue
        T = max(len(r["hist"]["mutant"]) for r in rs)
        M = np.full((len(rs), T), np.nan)
        for i, r in enumerate(rs):
            M[i, :len(r["hist"]["mutant"])] = r["hist"]["mutant"]
        ax.plot(np.nanmean(M, 0), color=COND_COLORS[c], label=f"{c} (mean)")
        ax.fill_between(np.arange(T), np.nanmin(M, 0), np.nanmax(M, 0),
                        color=COND_COLORS[c], alpha=0.15)
    if cancer.get("carrier"):
        for c in conds:
            rs = [r for r in rs_all if r["condition"] == c]
            T = max(len(r["hist"]["carrier"]) for r in rs)
            M = np.full((len(rs), T), np.nan)
            for i, r in enumerate(rs):
                M[i, :len(r["hist"]["carrier"])] = r["hist"]["carrier"]
            ax.plot(np.nanmean(M, 0), color=COND_COLORS[c], ls="--",
                    label=f"{c}: {'+'.join(cancer['carrier'])} carrier cells")
    ax.axvspan(0, dev_end, color="orange", alpha=0.12)
    ax.set(xlabel="generation", ylabel="cells",
           title="(c) Cells with somatic drivers (beyond germline)")
    ax.legend(fontsize=7)

    # (d) tumor genotypes
    ax = axes[1, 0]
    labels = []
    for c in conds:
        for r in rs_all:
            if r["condition"] == c and r["tumor"]:
                labels.append(f"{r['genotype']} ({c})")
    uniq = list(dict.fromkeys(labels))
    ax.barh(uniq[::-1], [labels.count(u) for u in uniq][::-1], color="#7f7f7f")
    ax.tick_params(axis="y", labelsize=7)
    ax.set(xlabel="tumors", title="(d) Somatic driver combinations in tumors")
    if not uniq:
        ax.text(0.5, 0.5, "no persistent tumors", ha="center", va="center", transform=ax.transAxes)

    # (e) cell-type composition of one run (a tumor if any)
    ax = axes[1, 1]
    ex = next((r for r in rs_all if r["tumor"]), rs_all[0])
    for key, col in TYPE_COLORS.items():
        ax.plot(ex["hist"][key], color=col, label=key)
    ax.plot(ex["hist"]["normal"], color="k", ls="--", lw=0.8, label="normal genotype")
    ax.axvspan(0, dev_end, color="orange", alpha=0.12)
    ax.set(xlabel="generation", ylabel="cells",
           title=f"(e) Cell types, {ex['condition']} seed {ex['seed']}"
                 f"{' (tumor)' if ex['tumor'] else ''}")
    ax.legend(fontsize=7)

    # (f) final tissue of that run, colored by genotype
    ax = axes[1, 2]
    g = ex["final_genotype"].astype(float)
    img = np.where(ex["final_grid"] == 1, g, np.nan)
    K = len(cancer["drivers"])
    im = ax.imshow(img, cmap="tab20", vmin=0, vmax=2 ** K - 1, interpolation="nearest")
    ax.contour(make_niche(len(img), niche_rad), levels=[0.5], colors="k", linewidths=0.6)
    present = sorted(set(int(v) for v in g[ex["final_grid"] == 1]))
    for v in present:
        ax.plot([], [], "s", color=plt.get_cmap("tab20")(v / max(2 ** K - 1, 1)),
                label=genotype_name(cancer, v))
    ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"(f) Final tissue, color = genotype (outline = niche)")

    fig.suptitle(f"{title_of(name)}", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def plot_paper_figures(results, rows, prefix, n_gens, threshold):
    names = list(dict.fromkeys(r["cancer"] for r in results))

    # Figure 1: incidence curves for every cancer
    ncol = min(3, len(names))
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.5 * nrow), squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        for c in ["sporadic", "hereditary"]:
            rs = [r for r in results if r["cancer"] == name and r["condition"] == c]
            if rs:
                _incidence(ax, rs, "t_detect", n_gens, COND_COLORS[c],
                           f"{c} ({sum(r['tumor'] for r in rs)}/{len(rs)})")
        ax.axvspan(0, dev_end, color="orange", alpha=0.12, label="development")
        ax.set(xlim=(0, n_gens), ylim=(0, 1.02), title=title_of(name),
               xlabel="detection generation", ylabel="cumulative incidence")
        ax.legend(fontsize=7, loc="upper left")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{prefix}_fig1_incidence.png", dpi=200)
    plt.close(fig)
    print(f"saved {prefix}_fig1_incidence.png")

    # Figure 2: P(tumor) with 95% CI, sporadic vs hereditary, plus regressed lesions
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    ax = axes[0]
    xpos = np.arange(len(names))
    for k, c in enumerate(["sporadic", "hereditary"]):
        for i, name in enumerate(names):
            s = next((s for s in rows if s["cancer"] == name and s["condition"] == c), None)
            if s is None:
                continue
            xx = i + (k - 0.5) * 0.35
            ax.bar(xx, s["p_tumor"], width=0.35, color=COND_COLORS[c],
                   label=c if i == 0 or (c == "hereditary" and name == names[0]) else None)
            ax.errorbar(xx, s["p_tumor"], yerr=[[s["p_tumor"] - s["ci_low"]],
                                                [s["ci_high"] - s["p_tumor"]]],
                        color="k", capsize=3, lw=1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COND_COLORS[c]) for c in COND_COLORS]
    ax.legend(handles, list(COND_COLORS), fontsize=8)
    ax.set_xticks(xpos, [title_of(n) for n in names], rotation=20, ha="right")
    ax.set(ylabel="P(persistent tumor)", ylim=(0, 1.05),
           title="Tumor probability (95% Wilson intervals)")
    ax = axes[1]
    for k, c in enumerate(["sporadic", "hereditary"]):
        for i, name in enumerate(names):
            s = next((s for s in rows if s["cancer"] == name and s["condition"] == c), None)
            if s is None:
                continue
            xx = i + (k - 0.5) * 0.35
            ax.bar(xx, s["lesions"] / s["n"], width=0.35, color=COND_COLORS[c], alpha=0.35)
            ax.bar(xx, s["tumors"] / s["n"], width=0.35, color=COND_COLORS[c])
    ax.set_xticks(xpos, [title_of(n) for n in names], rotation=20, ha="right")
    ax.set(ylabel="fraction of tissues", ylim=(0, 1.05),
           title="Lesions (light) vs persistent tumors (dark): the gap regressed")
    fig.tight_layout()
    fig.savefig(f"{prefix}_fig2_probability.png", dpi=200)
    plt.close(fig)
    print(f"saved {prefix}_fig2_probability.png")

    # Figure 3: events needed vs age at diagnosis
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    markers = {"sporadic": "o", "hereditary": "s"}
    for i, s in enumerate(rows):
        if s["median_t"] is None:
            continue
        ax.scatter(s["median_t"], s["mean_somatic"], s=40 + 25 * s["tumors"],
                   marker=markers[s["condition"]], color=COND_COLORS[s["condition"]], alpha=0.8)
        ax.annotate(title_of(s["cancer"]), (s["median_t"], s["mean_somatic"]), fontsize=7,
                    xytext=(5, 4 if i % 2 else -10), textcoords="offset points")
    ax.axvspan(0, dev_end, color="orange", alpha=0.12, label="development")
    ax.set(xlabel="median detection generation", ylabel="mean somatic drivers per tumor",
           title="Events needed vs age at diagnosis\n(circles sporadic, squares hereditary; "
                 "size ~ number of tumors)")
    ax.text(0.99, 0.01, "rates are scaled; compare orderings, not magnitudes",
            transform=ax.transAxes, ha="right", fontsize=6, color="gray")
    fig.tight_layout()
    fig.savefig(f"{prefix}_fig3_events_vs_age.png", dpi=200)
    plt.close(fig)
    print(f"saved {prefix}_fig3_events_vs_age.png")

    # Figure 4: gallery of final tissues (one tumor per cancer and condition)
    pairs = [(n, c) for n in names for c in ["sporadic", "hereditary"]
             if any(r["cancer"] == n and r["condition"] == c for r in results)]
    fig, axes = plt.subplots(1, len(pairs), figsize=(2.8 * len(pairs), 3.3), squeeze=False)
    for ax, (n, c) in zip(axes.ravel(), pairs):
        rs = [r for r in results if r["cancer"] == n and r["condition"] == c]
        ex = next((r for r in rs if r["tumor"]), rs[0])
        img = np.where(ex["final_grid"] == 1, ex["final_x"], np.nan)
        ax.imshow(img, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax.contour(make_niche(len(img), niche_rad), levels=[0.5], colors="w", linewidths=0.6)
        ax.set_title(f"{title_of(n)}\n{c}{', tumor' if ex['tumor'] else ''}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Final tissues (color = differentiation level x: dark stem, yellow terminal)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{prefix}_fig4_tissues.png", dpi=200)
    plt.close(fig)
    print(f"saved {prefix}_fig4_tissues.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--gens", type=int, default=2000)
    parser.add_argument("--threshold", type=int, default=600)
    parser.add_argument("--only", nargs="+", default=None, help="subset of cancers")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--mutator", type=float, default=mutator_factor,
                        help="instability strength (1 = off)")
    parser.add_argument("--tag", default="germline", help="prefix for output files")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    figs, data = os.path.join(here, "..", "figs"), os.path.join(here, "..", "data")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(data, exist_ok=True)

    mutator_factor = args.mutator
    tag = f"{args.tag}_k{args.mutator:g}"
    print(f"germline version: mutator_factor = {mutator_factor:g}, outputs tagged {tag}")
    if not args.skip_tests:
        run_tests()
    names = args.only or list(CANCERS)
    results = cancer_experiment(names, seeds=range(args.seeds), n_gens=args.gens,
                                threshold=args.threshold,
                                csv_path=os.path.join(data, f"{tag}_runs.csv"))
    rows = summarize(results, os.path.join(data, f"{tag}_summary.csv"))
    for name in names:
        plot_cancer_detail(name, results, os.path.join(figs, f"{tag}_cancer_{name}.png"),
                           args.gens, args.threshold)
    plot_paper_figures(results, rows, os.path.join(figs, f"{tag}_paper"), args.gens, args.threshold)
