#!/usr/bin/env python3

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
from turing import rd_step, rd_steady

# parameters
l = 40
d = 0.002          # background death, any cell
b = 0.5            # division probability
diff_speed = 0.03  # differentiation speed
x_div = 0.25       # progenitors divide only while x < x_div
x0 = 0.05          # x of a new progenitor
d_t = 0.05         # terminal-cell death
p_s = 0.5          # stem self-renewal
niche_rad = 5      # disk niche only

# niche field (Schnakenberg: u_t = gamma (a - u + u^2 v) + lap u + source,
#                            v_t = gamma (b - u^2 v) + d lap v)
niche_mode = "turing"     # "turing" or "disk"
escape_mode = "autocrine" # "autocrine" (NICHE_ESCAPE cells secrete u) or "rule" (ignore niche)
rd_a, rd_b, rd_d = 0.1, 0.9, 20.0   # d well above the Turing threshold for these a, b
rd_gamma = 0.5            # sets the spot spacing: ~7 niches on a 40 x 40 lattice
rd_dt = 0.01              # explicit Euler; needs dt < 1 / (4 d)
rd_spinup = 50000         # PDE steps before the tissue is seeded (the niche pattern forms)
rd_substeps = 50          # PDE steps per tissue generation
niche_threshold = 2.5     # niche = u > threshold (~7% of sites at steady state)
autocrine_rate = 0.3      # u production per secreting cell; ~10+ clustered cells nucleate a niche
B = 6              # number of times a progenitor cell can divide
dev_end = 300      # generations counted as development (tissue reaches homeostasis by ~200)

# phenotypes
ARREST = 1         # differentiation slowed to diff_speed * the cancer's arrest_factor
IMMORTAL = 2       # replicative budget ignored
SELF_RENEW = 4     # stem daughters stay stem with probability p_s_high
PROLIF = 8         # division probability multiplied by prolif_factor
NICHE_ESCAPE = 16  # autocrine mode: secretes niche activator; rule mode: stemness anywhere
MUTATOR = 32       # genomic instability: drivers of the cancer's mutator_kinds arise
                   # mutator_factor x faster in this cell's daughters
MUTATOR_HET = 64   # one allele of an instability gene lost: partial boost (het_fraction)
EFFECT_NAMES = {ARREST: "ARREST", IMMORTAL: "IMMORTAL", SELF_RENEW: "SELF_RENEW",
                PROLIF: "PROLIF", NICHE_ESCAPE: "NICHE_ESCAPE", MUTATOR: "MUTATOR",
                MUTATOR_HET: "MUTATOR_HET"}
TRANSFORMED = ARREST | IMMORTAL   # a clone with both can, in principle, grow without limit

arrest_factor = 0.05   # default, used if a cancer does not set its own
p_s_high = 0.9
prolif_factor = 1.5
mutator_factor = 20.0   # instability strength k; explore 1, 5, 20
het_fraction = 0.0      # heterozygous boost = 1 + het_fraction * (k - 1); 0 = recessive
lethal_rate = 0.005     # baseline lethal-mutation probability per division (cost of instability)
immune = 0.0            # immune kill probability per somatic driver per micro-step (0 = off)
mosaic_fraction = 0.0   # mosaic condition: P(founder carries germline); 0 = condition not run
conv_size = 50          # a clone "expanded" if it ever reached this many cells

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
            # first allele: germline only (somatic rate 0 keeps sporadic Ewing as in peds.py)
            dict(name="DNA_REPAIR_mut", rate=0.0, window=(0, INF), compartment="any",
                 kind="point"),
            dict(name="DNA_REPAIR_LOH", rate=LOH, window=(0, INF), compartment="any",
                 kind="loh", requires="DNA_REPAIR_mut"),
        ],
        rules=[({"EWSR1-FLI1"}, ARREST | PROLIF | IMMORTAL),
               ({"STAG2"}, PROLIF),
               ({"CDKN2A"}, IMMORTAL),
               ({"DNA_REPAIR_mut"}, MUTATOR_HET),
               ({"DNA_REPAIR_mut", "DNA_REPAIR_LOH"}, MUTATOR)],
        germline=["DNA_REPAIR_mut"],       # germline DNA-repair variants (Brohl et al. 2017)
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
            dict(name="TP53_mut", rate=MU, window=(0, INF), compartment="any", kind="point"),
            dict(name="TP53_LOH", rate=LOH, window=(0, INF), compartment="any", kind="loh",
                 requires="TP53_mut"),
            dict(name="MYO_BLOCK", rate=MU, window=(0, INF), compartment="stem", kind="point"),
        ],
        rules=[({"PAX3-FOXO1"}, ARREST | PROLIF | IMMORTAL),   # fusion-positive route
               ({"RAS"}, PROLIF),                              # fusion-negative route ...
               ({"TP53_mut"}, MUTATOR_HET),                    # one allele: partial at most
               ({"TP53_mut", "TP53_LOH"}, IMMORTAL | MUTATOR), # p53 loss: genomic instability
               ({"MYO_BLOCK"}, ARREST | NICHE_ESCAPE)],
        germline=["TP53_mut"],             # Li-Fraumeni syndrome: one inherited allele
        mutator_kinds={"point"},
        arrest_factor=0.0,   # myogenic differentiation block is maintained in RMS
        carrier=[],
    ),
    "b_all": dict(
        drivers=[
            dict(name="ETV6-RUNX1", rate=FUSION, window=(0, dev_end), compartment="any",
                 kind="fusion"),
            dict(name="CDKN2A", rate=MU, window=(0, INF), compartment="any", kind="point"),
            dict(name="PAX5_mut", rate=MU, window=(0, INF), compartment="any", kind="point"),
            dict(name="PAX5_LOH", rate=LOH, window=(0, INF), compartment="any", kind="loh",
                 requires="PAX5_mut"),
        ],
        rules=[({"ETV6-RUNX1"}, ARREST | SELF_RENEW),   # preleukemic clone
               ({"CDKN2A"}, IMMORTAL),
               ({"PAX5_mut", "PAX5_LOH"}, PROLIF)],     # tumors lose wild-type PAX5 (9p loss)
        germline=["PAX5_mut"],             # familial pre-B ALL (Shah et al. 2013)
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

def make_niche(size, radius):
    i, j = np.indices((size, size))
    return (i - size / 2 + 0.5) ** 2 + (j - size / 2 + 0.5) ** 2 <= radius ** 2


def make_field(size, rng):
    u, v = rd_steady(size, rd_a, rd_b, rd_d, rd_gamma, rd_dt, rd_spinup, rng)
    return u, v, u > niche_threshold


def update_field(field, niche, grid, genotype, ph_table):
    if escape_mode == "autocrine":
        secreting = (grid == 1) & ((ph_table[genotype] & NICHE_ESCAPE) > 0)
        source = autocrine_rate * secreting
    else:
        source = 0.0
    u, v = field["u"], field["v"]
    for _ in range(rd_substeps):
        u, v = rd_step(u, v, rd_a, rd_b, rd_d, rd_gamma, rd_dt, source)
    field["u"], field["v"] = u, v
    niche[:] = u > niche_threshold


def make_tissue(size, rng, cancer, condition="sporadic", n_founders=3):
    if niche_mode == "turing":
        field_rng = np.random.default_rng(rng.integers(2 ** 32))
        u, v, niche = make_field(size, field_rng)
        field = dict(u=u, v=v, u0=u.copy())
    else:
        niche, field = make_niche(size, niche_rad), None
    grid = np.zeros((size, size), dtype=int)
    x = np.zeros((size, size), dtype=float)
    budget = np.zeros((size, size), dtype=int)
    genotype = np.zeros((size, size), dtype=int)
    clone = np.zeros((size, size), dtype=int)   # clone id 0 = founder lineage
    sites = np.argwhere(niche)
    germ = mask(cancer, cancer["germline"]) if condition != "sporadic" else 0
    for r, c in sites[rng.choice(len(sites), n_founders, replace=False)]:
        grid[r, c] = 1
        if condition == "mosaic":
            genotype[r, c] = germ if rng.random() < mosaic_fraction else 0
        else:
            genotype[r, c] = germ
    return grid, x, budget, genotype, clone, niche, field


def kill(grid, x, budget, genotype, r, c, clone=None):
    grid[r, c] = 0
    x[r, c] = 0
    budget[r, c] = 0
    genotype[r, c] = 0
    if clone is not None:
        clone[r, c] = 0


def mutator_boost(ph):
    if ph & MUTATOR:
        return mutator_factor
    if ph & MUTATOR_HET:
        return 1.0 + het_fraction * (mutator_factor - 1.0)
    return 1.0


def lethal_probability(boost):
    return 1.0 - (1.0 - lethal_rate) ** (boost - 1.0) if boost > 1.0 else 0.0


def escape_bypasses():
    return escape_mode == "rule" or niche_mode == "disk"


# dynamics
def acquire_drivers(cancer, genotype, gen, parent_is_stem, rng, boost=1.0):
    kinds = cancer.get("mutator_kinds", {"point"})
    for k, driver in enumerate(cancer["drivers"]):
        bit = 1 << k
        t0, t1 = driver["window"]
        comp = driver["compartment"]
        in_window = t0 <= gen < t1
        in_compartment = (comp == "any" or (comp == "stem" and parent_is_stem)
                          or (comp == "progenitor" and not parent_is_stem))
        needs = driver.get("requires")
        has_requirement = needs is None or (genotype & driver_bit(cancer, needs))
        rate = driver["rate"] * (boost if driver.get("kind") in kinds else 1.0)
        if in_window and in_compartment and has_requirement and rng.random() < rate:
            genotype |= bit
    return genotype


def place_daughter(grid, x, budget, genotype, clone, births, r, c, cancer, table, gen,
                   neighbor_fn, rng, ph=0):
    empties = find_empty_neighbors(grid, r, c, neighbor_fn)
    if not empties:
        return "blocked"
    boost = mutator_boost(ph)
    if boost > 1.0 and rng.random() < lethal_probability(boost):
        return "lethal"
    daughter = empties[rng.integers(len(empties))]
    grid[daughter] = 1
    parent_geno = int(genotype[r, c])
    new_geno = acquire_drivers(cancer, parent_geno, gen, x[r, c] == 0, rng, boost)
    genotype[daughter] = new_geno
    if new_geno != parent_geno:                       # a new driver: a new clone is born
        parent_id = int(clone[r, c])
        parent_root = births[parent_id - 1]["root"] if parent_id else 0
        is_transformed = table[new_geno] & TRANSFORMED == TRANSFORMED
        # a transformation event starts a new lineage; subclones inside it keep its root
        root = len(births) + 1 if is_transformed and not parent_root else parent_root
        births.append(dict(gen=gen, genotype=new_geno, ph=table[new_geno], root=root,
                           max_size=1))
        clone[daughter] = len(births)                 # ids start at 1
    else:
        clone[daughter] = clone[r, c]
    return daughter


def micro_step(grid, x, budget, genotype, clone, births, niche, cancer, table, gen,
               neighbor_fn, rng, germ=0):
    occupied = np.argwhere(grid == 1)
    if len(occupied) == 0:
        return "none"
    r, c = occupied[rng.integers(len(occupied))]
    ph = table[genotype[r, c]]

    # base death (any cell)
    if rng.random() < d:
        kill(grid, x, budget, genotype, r, c, clone)
        return "die"

    # immune surveillance: somatic drivers are foreign, germline variants are self
    if immune > 0:
        n_foreign = bin(int(genotype[r, c]) & ~germ).count("1")
        if n_foreign and rng.random() < immune * n_foreign:
            kill(grid, x, budget, genotype, r, c, clone)
            return "immune"

    # terminal branch
    if x[r, c] >= 1:
        if rng.random() < d_t:
            kill(grid, x, budget, genotype, r, c, clone)
            return "die"
        return "none"

    b_eff = min(b * (prolif_factor if ph & PROLIF else 1.0), 1.0)
    args = (grid, x, budget, genotype, clone, births, r, c, cancer, table, gen, neighbor_fn, rng, ph)

    # stem branch
    if x[r, c] == 0:
        if not niche[r, c] and not (ph & NICHE_ESCAPE and escape_bypasses()):
            x[r, c] = x0
            budget[r, c] = B
            return "exit_niche"
        if rng.random() < b_eff:
            daughter = place_daughter(*args)
            if isinstance(daughter, str):
                return daughter
            stays_stem = niche[daughter] or (ph & NICHE_ESCAPE and escape_bypasses())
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
        daughter = place_daughter(*args)
        if daughter == "blocked":
            label = "blocked"
        else:                                       
            budget[r, c] = max(budget[r, c] - 1, 0)
            if daughter == "lethal":
                label = "lethal"
            else:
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
               mutant=int((alive & somatic).sum()),
               niche_area=int(niche.sum()))
    out["carrier"] = (int((alive & ((genotype & carrier_mask) == carrier_mask)).sum())
                      if carrier_mask else 0)
    return out


def update_clone_sizes(grid, clone, births):
    if not births:
        return
    roots = np.array([0] + [bt["root"] for bt in births])
    sizes = np.bincount(roots[clone[grid == 1]], minlength=len(births) + 1)
    for i, n in enumerate(sizes[1:]):
        if n > births[i]["max_size"]:
            births[i]["max_size"] = int(n)


def sim(cancer, condition, seed, n_gens, size=l, neighbor_fn=moore_neighborhood,
        verbose=False, report_every=100):
    rng = np.random.default_rng(seed)
    grid, x, budget, genotype, clone, niche, field = make_tissue(size, rng, cancer, condition)
    table = build_table(cancer)
    ph_table = np.array(table)
    germ = mask(cancer, cancer["germline"]) if condition != "sporadic" else 0
    carrier_mask = mask(cancer, cancer.get("carrier", []))
    births = []
    hist = []
    t0 = time.time()
    for gen in range(n_gens):
        n = grid.sum()
        if n == 0:
            break
        for _ in range(n):
            micro_step(grid, x, budget, genotype, clone, births, niche, cancer, table, gen,
                       neighbor_fn, rng, germ)
        if field is not None:
            update_field(field, niche, grid, genotype, ph_table)
        update_clone_sizes(grid, clone, births)
        hist.append(counts(grid, x, genotype, niche, germ, carrier_mask))
        if verbose and ((gen + 1) % report_every == 0 or gen + 1 == n_gens):
            h = hist[-1]
            print(f"    gen {gen + 1:5d}/{n_gens} | cells {h['cells']:5d} | stem {h['stem']:4d} | "
                  f"prog {h['progenitor']:5d} | term {h['terminal']:5d} | "
                  f"mutant {h['mutant']:5d} | {time.time() - t0:6.1f} s", flush=True)
    final_genotypes = genotype[grid == 1]
    return hist, final_genotypes, (grid, x, genotype, niche, clone, births, field)

def detect_tumor(hist, threshold):
    cells = [h["cells"] for h in hist]
    if not cells or cells[-1] < threshold:
        return False, None
    t = len(cells) - 1
    while t > 0 and cells[t - 1] >= threshold:
        t -= 1
    return True, t + 1


def detect_lesion(hist, threshold):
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
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return p, max(centre - half, 0.0), min(centre + half, 1.0)


def with_rates(cancer, factor=None, overrides=None):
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
    global mutator_factor, het_fraction, lethal_rate, immune, mosaic_fraction
    global niche_mode, escape_mode
    saved = (mutator_factor, het_fraction, lethal_rate, immune, mosaic_fraction)
    saved_modes = (niche_mode, escape_mode)
    rng = np.random.default_rng(0)
    rb = CANCERS["retinoblastoma"]
    rms = CANCERS["rhabdomyosarcoma"]
    size = 20
    empty_niche = np.zeros((size, size), dtype=bool)

    def lone_cell(xval, bud, geno):
        g = np.zeros((size, size), dtype=int)
        xx = np.zeros((size, size), dtype=float)
        bb = np.zeros((size, size), dtype=int)
        gg = np.zeros((size, size), dtype=int)
        cl = np.zeros((size, size), dtype=int)
        g[10, 10], xx[10, 10], bb[10, 10], gg[10, 10] = 1, xval, bud, geno
        return g, xx, bb, gg, cl

    def step(g, xx, bb, gg, cl, cancer, tab, births=None, niche=empty_niche, germ=0):
        return micro_step(g, xx, bb, gg, cl, [] if births is None else births, niche, cancer,
                          tab, 0, moore_neighborhood, rng, germ)

    # genotype -> phenotype: one RB1 hit does nothing, both give ARREST | IMMORTAL
    table = build_table(rb)
    assert table == [0, 0, 0, 3, 8, 8, 8, 11], f"retinoblastoma table: got {table}"

    # two-hit TP53: one allele gives only MUTATOR_HET, both give IMMORTAL | MUTATOR
    rms_table = build_table(rms)
    p53, p53_loh = driver_bit(rms, "TP53_mut"), driver_bit(rms, "TP53_LOH")
    assert rms_table[p53] == MUTATOR_HET, f"TP53 heterozygote: got {rms_table[p53]}"
    assert rms_table[p53 | p53_loh] & (IMMORTAL | MUTATOR) == IMMORTAL | MUTATOR, \
        "TP53 biallelic loss lacks IMMORTAL | MUTATOR"
    assert not rms_table[p53] & IMMORTAL, "TP53 heterozygote is IMMORTAL"

    # mutator boost: recessive heterozygote = no boost; het_fraction interpolates to k
    mutator_factor, het_fraction = 20.0, 0.0
    assert mutator_boost(MUTATOR_HET) == 1.0 and mutator_boost(MUTATOR) == 20.0
    het_fraction = 0.5
    assert abs(mutator_boost(MUTATOR_HET) - 10.5) < 1e-12, "het boost wrong"
    het_fraction = 0.0

    # instability cost: zero without instability, grows with k
    lethal_rate = 0.005
    assert lethal_probability(1.0) == 0.0, "cost with no instability"
    assert 0 < lethal_probability(5.0) < lethal_probability(20.0) < 1, "cost not increasing in k"

    # MUTATOR progenitor with a huge cost loses every daughter
    lethal_rate = 0.999
    full = p53 | p53_loh
    born = 0
    for _ in range(30):
        g, xx, bb, gg, cl = lone_cell(0.06, 4, full)
        step(g, xx, bb, gg, cl, rms, rms_table)
        born += g.sum() - g[10, 10]
    assert born == 0, f"lethal cost: {born} daughters survived"
    lethal_rate = saved[2]

    # kill clears every array
    g, xx, bb, gg, cl = lone_cell(0.3, 4, 3)
    cl[10, 10] = 7
    kill(g, xx, bb, gg, 10, 10, cl)
    assert g[10, 10] == xx[10, 10] == bb[10, 10] == gg[10, 10] == cl[10, 10] == 0, \
        "kill left state behind"

    # germline drivers in every founder for hereditary runs, none for sporadic,
    # and in founders of both kinds for a 50% mosaic (over many tissues)
    niche_mode = "disk"                              # founder checks do not need the field
    g, _, _, gg, _, _, _ = make_tissue(40, rng, rb, "hereditary")
    assert np.all(gg[g == 1] == driver_bit(rb, "RB1_mut")), "hereditary founders lack germline"
    g, _, _, gg, _, _, _ = make_tissue(40, rng, rb, "sporadic")
    assert np.all(gg[g == 1] == 0), "sporadic founders carry drivers"
    mosaic_fraction = 0.5
    carried = []
    for _ in range(40):
        g, _, _, gg, _, _, _ = make_tissue(40, rng, rb, "mosaic")
        carried.extend(gg[g == 1] > 0)
    assert 0 < sum(carried) < len(carried), "mosaic founders all alike"
    mosaic_fraction = saved[4]
    niche_mode = saved_modes[0]

    # time window
    always = with_rates(rb, overrides={"RB1_mut": 1.0, "RB1_LOH": 1.0, "MYCN": 1.0})
    geno = acquire_drivers(always, 0, dev_end, False, rng)
    assert not geno & driver_bit(rb, "RB1_mut"), "RB1_mut appeared after dev_end"
    assert not geno & driver_bit(rb, "RB1_LOH"), "RB1_LOH appeared after dev_end"
    assert geno & driver_bit(rb, "MYCN"), "MYCN (no window) failed to appear"

    # requires
    loh_only = with_rates(rb, overrides={"RB1_mut": 0.0, "RB1_LOH": 1.0, "MYCN": 0.0})
    for _ in range(200):
        geno = acquire_drivers(loh_only, 0, 0, False, rng)
        assert not geno & driver_bit(rb, "RB1_LOH"), "RB1_LOH appeared without RB1_mut"
    geno = acquire_drivers(loh_only, driver_bit(rb, "RB1_mut"), 0, False, rng)
    assert geno & driver_bit(rb, "RB1_LOH"), "RB1_LOH failed to appear after RB1_mut"

    # mutator_kinds
    tiny = with_rates(rms, overrides={"PAX3-FOXO1": 0.0, "RAS": 0.01, "TP53_mut": 0.0,
                                      "TP53_LOH": 0.01, "MYO_BLOCK": 0.0})
    n = 20000
    ras = sum(bool(acquire_drivers(tiny, p53, 0, False, rng, 20.0) & driver_bit(rms, "RAS"))
              for _ in range(n)) / n
    loh = sum(bool(acquire_drivers(tiny, p53, 0, False, rng, 20.0) & p53_loh)
              for _ in range(n)) / n
    assert 0.15 < ras < 0.25 and 0.005 < loh < 0.015, f"boosted rates: RAS {ras}, LOH {loh}"

    # compartment
    ew = with_rates(CANCERS["ewing"], overrides={"EWSR1-FLI1": 1.0, "STAG2": 0.0, "CDKN2A": 0.0})
    fusion = driver_bit(ew, "EWSR1-FLI1")
    assert not acquire_drivers(ew, 0, 0, True, rng) & fusion, "fusion arose in a stem daughter"
    assert acquire_drivers(ew, 0, 0, False, rng) & fusion, "fusion failed in a progenitor daughter"

    # clone tracking
    certain = with_rates(rb, overrides={"RB1_mut": 1.0, "RB1_LOH": 0.0, "MYCN": 0.0})
    births = []
    g, xx, bb, gg, cl = lone_cell(0.06, 4, 0)
    for _ in range(50):
        step(g, xx, bb, gg, cl, certain, build_table(certain), births)
        if g.sum() >= 2:
            break
    assert len(births) == 1 and births[0]["genotype"] == driver_bit(rb, "RB1_mut"), \
        f"clone birth not recorded: {births}"
    assert set(cl[g == 1]) == {0, 1}, f"clone ids wrong: {set(cl[g == 1])}"
    assert births[0]["root"] == 0, "a non-transformed clone started a lineage"

    # a transformation event starts a lineage; a later subclone stays in it
    sub = with_rates(rb, overrides={"RB1_mut": 0.0, "RB1_LOH": 0.0, "MYCN": 1.0})
    births = [dict(gen=0, genotype=3, ph=build_table(rb)[3], root=1, max_size=1)]
    g, xx, bb, gg, cl = lone_cell(0.06, 4, 3)
    cl[10, 10] = 1
    for _ in range(50):
        step(g, xx, bb, gg, cl, sub, build_table(sub), births)
        if len(births) == 2:
            break
    assert len(births) == 2 and births[1]["root"] == 1, f"subclone left its lineage: {births}"
    update_clone_sizes(g, cl, births)
    assert births[0]["max_size"] == 2, f"lineage size {births[0]['max_size']}, expected 2"

    # replicative budget: a young progenitor with budget 0 never divides ...
    plain = build_table(rb)
    g, xx, bb, gg, cl = lone_cell(0.06, 0, 0)
    for _ in range(300):
        step(g, xx, bb, gg, cl, rb, plain)
        xx[10, 10] = min(xx[10, 10], 0.06)          
        if g[10, 10] == 0:
            break
    assert g.sum() <= 1, f"budget 0: progenitor divided ({g.sum()} cells)"

    # unless it is IMMORTAL (RB1_mut + RB1_LOH gives ARREST | IMMORTAL)
    divided = False
    for trial in range(20):
        g, xx, bb, gg, cl = lone_cell(0.06, 0, 3)
        for _ in range(50):
            step(g, xx, bb, gg, cl, rb, plain)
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
        g, xx, bb, gg, cl = lone_cell(0.5, 0, geno)
        step(g, xx, bb, gg, cl, cancer, tab)
        if g[10, 10] == 1:
            assert (xx[10, 10] > 0.5) == should_move, \
                f"arrest_factor: x went 0.5 -> {xx[10, 10]}, expected moved={should_move}"

    # niche: a normal stem cell outside the niche becomes a progenitor. A NICHE_ESCAPE stem
    # cell (RMS MYO_BLOCK) stays a stem cell under the old rule, but not in autocrine mode,
    # where it has to build a niche by secreting activator
    escape = driver_bit(rms, "MYO_BLOCK")
    for mode, geno, should_stay_stem in [("rule", 0, False), ("rule", escape, True),
                                         ("autocrine", escape, False)]:
        escape_mode = mode
        for _ in range(50):
            g, xx, bb, gg, cl = lone_cell(0.0, 0, geno)
            step(g, xx, bb, gg, cl, rms, rms_table)
            if g[10, 10] == 1:                       # skip the rare background death
                break
        assert (xx[10, 10] == 0) == should_stay_stem, \
            f"{mode}, escape={bool(geno)}: x is {xx[10, 10]}, expected stem={should_stay_stem}"
    escape_mode = saved_modes[1]

    # field: with no secreting cells the Turing niche persists at roughly constant area;
    # a cluster of secreting cells in a trough nucleates a new niche there
    if niche_mode == "turing":
        u, v, niche0 = make_field(l, np.random.default_rng(1))
        field, niche = dict(u=u, v=v), niche0.copy()
        empty = np.zeros((l, l), dtype=int)
        ph_tab = np.array(rms_table)
        for _ in range(100):
            update_field(field, niche, empty, empty, ph_tab)
        assert 0.03 < niche.mean() < 0.15, f"niche fraction {niche.mean():.3f} out of range"
        assert abs(int(niche.sum()) - int(niche0.sum())) < 0.3 * niche0.sum(), "niche drifted"
        r0, c0 = np.unravel_index(np.argmin(field["u"]), field["u"].shape)
        cells = np.zeros((l, l), dtype=int)
        genos = np.zeros((l, l), dtype=int)
        for i in range(-2, 3):
            for j in range(-2, 3):
                cells[(r0 + i) % l, (c0 + j) % l] = 1
                genos[(r0 + i) % l, (c0 + j) % l] = escape
        escape_mode = "autocrine"
        for _ in range(100):
            update_field(field, niche, cells, genos, ph_tab)
        assert niche[r0, c0], "autocrine cluster failed to nucleate a niche"
        escape_mode = saved_modes[1]

    # immune surveillance: kills cells with somatic drivers, spares germline-only cells
    immune = 1.0
    ras_bit = driver_bit(rms, "RAS")
    g, xx, bb, gg, cl = lone_cell(0.06, 4, ras_bit)
    step(g, xx, bb, gg, cl, rms, rms_table)
    assert g[10, 10] == 0, "immune: somatic mutant survived with immune = 1"
    spared = 0
    for _ in range(20):
        g, xx, bb, gg, cl = lone_cell(0.06, 4, p53)
        step(g, xx, bb, gg, cl, rms, rms_table, germ=p53)
        spared += g[10, 10]
    assert spared >= 18, f"immune killed germline-only cells ({20 - spared}/20)"
    immune = saved[3]

    # tumor detection on made-up data
    fake = [{"cells": c} for c in [400, 700, 300, 650, 700, 800]]
    assert detect_tumor(fake, 600) == (True, 4), f"detect_tumor: got {detect_tumor(fake, 600)}"
    assert detect_tumor(fake[:3], 600) == (False, None), "detect_tumor: false positive"
    assert detect_tumor([], 600) == (False, None), "detect_tumor: empty history"
    assert detect_lesion(fake[:3], 600) == (True, 2), "detect_lesion: missed a regressed lesion"

    # homeostasis: with every driver rate 0, the tissue grows, then holds a steady size
    hist, final, (_, _, _, _, _, births, _) = sim(with_rates(rb, factor=0.0), "sporadic", 0, 400)
    cells = np.array([h["cells"] for h in hist])
    late = cells[-200:]
    assert len(cells) == 400, "no-mutation tissue went extinct"
    assert np.all(final == 0) and not births, "drivers appeared with all rates 0"
    assert 100 < late.mean() < 600, f"homeostatic size {late.mean():.0f} outside 100-600"
    assert late.std() / late.mean() < 0.2, f"tissue size not steady (CV {late.std() / late.mean():.2f})"

    mutator_factor, het_fraction, lethal_rate, immune, mosaic_fraction = saved
    niche_mode, escape_mode = saved_modes
    print("all tests passed")


def conditions_for(cancer):
    if not cancer["germline"]:
        return ["sporadic"]
    return ["sporadic", "hereditary"] + (["mosaic"] if mosaic_fraction > 0 else [])


def clone_stats(births, grid, clone, tumor):
    """Independent transformation events (a clone first gaining ARREST and IMMORTAL; its later
    subclones belong to the same lineage), how many lineages expanded to conv_size cells, and,
    for a tumor, the generation its largest lineage was transformed."""
    transformed = [bt for i, bt in enumerate(births) if bt["root"] == i + 1]
    tumor_birth = None
    if tumor and births:
        roots = np.array([0] + [bt["root"] for bt in births])[clone[grid == 1]]
        roots = roots[roots > 0]
        if len(roots):
            tumor_birth = births[int(np.bincount(roots).argmax()) - 1]["gen"]
    return dict(clones_born=len(births),
                transformed_born=len(transformed),
                transformed_expanded=sum(bt["max_size"] >= conv_size for bt in transformed),
                tumor_clone_birth=tumor_birth)


def cancer_experiment(names, seeds, n_gens, threshold, csv_path, size=l, verbose=True):
    """For each cancer: sporadic runs, plus hereditary (and mosaic) runs if it has a germline
    driver."""
    results = []
    runs = [(name, cond, seed) for name in names for cond in conditions_for(CANCERS[name])
            for seed in seeds]
    t_all = time.time()
    for k, (name, cond, seed) in enumerate(runs):
        cancer = CANCERS[name]
        t0 = time.time()
        hist, final_genotypes, (grid, x, genotype, niche, clone, births, field) = sim(
            cancer, cond, seed, n_gens, size=size)
        tumor, t_detect = detect_tumor(hist, threshold)
        lesion, t_lesion = detect_lesion(hist, threshold)
        germ = mask(cancer, cancer["germline"]) if cond != "sporadic" else 0
        dom = dominant_genotype(final_genotypes & ~germ) if tumor else 0
        h_dev = hist[min(dev_end, len(hist)) - 1] if hist else None
        cs = clone_stats(births, grid, clone, tumor)
        initial_niche = (field["u0"] > niche_threshold) if field else niche.copy()
        results.append(dict(
            cancer=name, condition=cond, seed=seed,
            tumor=tumor, t_detect=t_detect, lesion=lesion, t_lesion=t_lesion,
            regressed=lesion and not tumor,
            genotype=genotype_name(cancer, dom), n_somatic=bin(dom).count("1"),
            carrier_at_dev=bool(h_dev and h_dev["carrier"] > 0),
            cell_gens=int(sum(h["cells"] for h in hist)),
            latency=(t_detect - cs["tumor_clone_birth"]
                     if tumor and cs["tumor_clone_birth"] is not None else None),
            **cs,
            hist={key: np.array([h[key] for h in hist]) for key in hist[0]} if hist else {},
            final_grid=grid.copy(), final_genotype=genotype.copy(), final_x=x.copy(),
            final_niche=niche.copy(), initial_niche=initial_niche,
            final_u=field["u"].copy() if field else None,
            initial_u=field["u0"] if field else None,
            niche_gain=int((niche & ~initial_niche).sum()),
            n_secreting=int(((grid == 1)
                             & ((np.array(build_table(cancer))[genotype] & NICHE_ESCAPE) > 0)).sum()),
            niche_loss=int((initial_niche & ~niche).sum())))
        if verbose:
            if tumor:
                status = f"TUMOR at gen {t_detect} ({genotype_name(cancer, dom)})"
            elif lesion:
                status = f"lesion at gen {t_lesion}, regressed"
            else:
                status = "no tumor"
            print(f"[{k + 1}/{len(runs)}] {name:16s} {cond:10s} seed {seed:2d}: {status} "
                  f"| transformed clones {cs['transformed_born']}, "
                  f"expanded {cs['transformed_expanded']} "
                  f"| niche +{results[-1]['niche_gain']}/-{results[-1]['niche_loss']} "
                  f"| {time.time() - t0:5.1f} s (total {time.time() - t_all:6.0f} s)", flush=True)

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cancer", "condition", "seed", "tumor", "t_detect", "lesion", "t_lesion",
                    "regressed", "tumor_genotype", "n_somatic_drivers", "carrier_at_dev_end",
                    "clones_born", "transformed_born", "transformed_expanded",
                    "tumor_clone_birth", "latency", "cell_generations",
                    "niche_area_final", "niche_gain", "niche_loss",
                    "final_cells", "n_gens", "threshold", "mutator_factor", "het_fraction",
                    "lethal_rate", "immune", "mosaic_fraction", "niche_mode", "escape_mode",
                    "autocrine_rate"])
        for r in results:
            cells = r["hist"].get("cells", [0])
            w.writerow([r["cancer"], r["condition"], r["seed"], int(r["tumor"]),
                        r["t_detect"] or "", int(r["lesion"]), r["t_lesion"] or "",
                        int(r["regressed"]), r["genotype"] if r["tumor"] else "",
                        r["n_somatic"] if r["tumor"] else "", int(r["carrier_at_dev"]),
                        r["clones_born"], r["transformed_born"], r["transformed_expanded"],
                        "" if r["tumor_clone_birth"] is None else r["tumor_clone_birth"],
                        "" if r["latency"] is None else r["latency"], r["cell_gens"],
                        int(r["final_niche"].sum()), r["niche_gain"], r["niche_loss"],
                        cells[-1], n_gens, threshold, mutator_factor, het_fraction,
                        lethal_rate, immune, mosaic_fraction, niche_mode, escape_mode,
                        autocrine_rate])
    if verbose:
        print(f"saved {csv_path}")
    return results


def summary_rows(results):
    rows = []
    for name in dict.fromkeys(r["cancer"] for r in results):
        for cond in COND_COLORS:
            rs = [r for r in results if r["cancer"] == name and r["condition"] == cond]
            if not rs:
                continue
            tum = [r for r in rs if r["tumor"]]
            p, lo, hi = wilson(len(tum), len(rs))
            carriers = [r for r in rs if r["carrier_at_dev"]]
            geno = {}
            for r in tum:
                geno[r["genotype"]] = geno.get(r["genotype"], 0) + 1
            born = sum(r["transformed_born"] for r in rs)
            expanded = sum(r["transformed_expanded"] for r in rs)
            lat = [r["latency"] for r in tum if r["latency"] is not None]
            rows.append(dict(
                cancer=name, condition=cond, n=len(rs), tumors=len(tum),
                p_tumor=p, ci_low=lo, ci_high=hi,
                lesions=sum(r["lesion"] for r in rs), regressed=sum(r["regressed"] for r in rs),
                median_t=float(np.median([r["t_detect"] for r in tum])) if tum else None,
                mean_somatic=float(np.mean([r["n_somatic"] for r in tum])) if tum else None,
                carriers=len(carriers),
                p_tumor_given_carrier=(np.mean([r["tumor"] for r in carriers]) if carriers else None),
                transformed_per_run=born / len(rs),
                expanded_per_run=expanded / len(rs),
                # of all transformed clones born, the fraction that became the tumor
                conversion=len(tum) / born if born else None,
                tumors_per_1e6_cell_gens=1e6 * len(tum) / max(sum(r["cell_gens"] for r in rs), 1),
                median_latency=float(np.median(lat)) if lat else None,
                niche_gain_per_run=float(np.mean([r["niche_gain"] for r in rs])),
                niche_gain_tumors=(float(np.mean([r["niche_gain"] for r in tum])) if tum else None),
                niche_gain_no_tumor=(float(np.mean([r["niche_gain"] for r in rs if not r["tumor"]]))
                                     if len(tum) < len(rs) else None),
                genotypes=geno))
    return rows


def summarize(results, csv_path):
    rows = summary_rows(results)
    print(f"\n{'cancer':17s} {'cond':10s} {'tumors':>7s} {'95% CI':>13s} {'regr':>5s} "
          f"{'med t':>6s} {'drivers':>7s} {'transf/run':>10s} {'exp/run':>8s} {'conv':>6s} "
          f"{'latency':>7s} {'niche+':>6s}  tumor genotypes")
    for s in rows:
        med = f"{s['median_t']:.0f}" if s["median_t"] is not None else "-"
        drv = f"{s['mean_somatic']:.1f}" if s["mean_somatic"] is not None else "-"
        conv = f"{s['conversion']:.3f}" if s["conversion"] is not None else "-"
        lat = f"{s['median_latency']:.0f}" if s["median_latency"] is not None else "-"
        gs = ", ".join(f"{g}: {n}" for g, n in sorted(s["genotypes"].items(), key=lambda x: -x[1]))
        print(f"{s['cancer']:17s} {s['condition']:10s} {s['tumors']:3d}/{s['n']:<3d} "
              f"[{s['ci_low']:.2f}, {s['ci_high']:.2f}] {s['regressed']:5d} {med:>6s} {drv:>7s} "
              f"{s['transformed_per_run']:10.1f} {s['expanded_per_run']:8.1f} {conv:>6s} "
              f"{lat:>7s} {s['niche_gain_per_run']:6.1f}  {gs or '-'}")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cancer", "condition", "n", "tumors", "p_tumor", "ci_low", "ci_high",
                    "lesions", "regressed", "median_t_detect", "mean_somatic_drivers",
                    "carriers_at_dev_end", "p_tumor_given_carrier", "transformed_per_run",
                    "expanded_per_run", "conversion", "tumors_per_1e6_cell_gens",
                    "median_latency", "niche_gain_per_run", "niche_gain_tumors",
                    "niche_gain_no_tumor", "tumor_genotypes"])
        for s in rows:
            opt = lambda v: "" if v is None else v
            w.writerow([s["cancer"], s["condition"], s["n"], s["tumors"], f"{s['p_tumor']:.3f}",
                        f"{s['ci_low']:.3f}", f"{s['ci_high']:.3f}", s["lesions"], s["regressed"],
                        opt(s["median_t"]), opt(s["mean_somatic"]),
                        s["carriers"] if CANCERS[s["cancer"]].get("carrier") else "",
                        opt(s["p_tumor_given_carrier"]), f"{s['transformed_per_run']:.2f}",
                        f"{s['expanded_per_run']:.2f}", opt(s["conversion"]),
                        f"{s['tumors_per_1e6_cell_gens']:.3f}", opt(s["median_latency"]),
                        f"{s['niche_gain_per_run']:.2f}", opt(s["niche_gain_tumors"]),
                        opt(s["niche_gain_no_tumor"]),
                        "; ".join(f"{g}: {n}" for g, n in s["genotypes"].items())])
    print(f"saved {csv_path}")
    return rows


# ---------------------------------------------------------------- figures
COND_COLORS = {"sporadic": "#d62728", "hereditary": "#1f77b4", "mosaic": "#8c564b"}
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
    conds = [c for c in COND_COLORS if any(r["condition"] == c for r in rs_all)]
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
    ax.contour(ex["initial_niche"], levels=[0.5], colors="gray", linewidths=0.6, linestyles=":")
    ax.contour(ex["final_niche"], levels=[0.5], colors="k", linewidths=0.6)
    present = sorted(set(int(v) for v in g[ex["final_grid"] == 1]))
    for v in present:
        ax.plot([], [], "s", color=plt.get_cmap("tab20")(v / max(2 ** K - 1, 1)),
                label=genotype_name(cancer, v))
    ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(f) Final tissue, color = genotype\n(solid = final niche, dotted = initial)")

    fig.suptitle(f"{title_of(name)}", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")

def plot_paper_figures(results, rows, prefix, n_gens, threshold):
    names = list(dict.fromkeys(r["cancer"] for r in results))
    conds = [c for c in COND_COLORS if any(r["condition"] == c for r in results)]
    width = 0.8 / len(conds)

    def offset(k):
        return (k - (len(conds) - 1) / 2) * width

    def row_for(name, c):
        return next((s for s in rows if s["cancer"] == name and s["condition"] == c), None)

    # Figure 1: tumor-free survival (Kaplan-Meier; runs without a tumor are censored at n_gens)
    ncol = min(3, len(names))
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.5 * nrow), squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        for c in conds:
            rs = [r for r in results if r["cancer"] == name and r["condition"] == c]
            if not rs:
                continue
            times = np.sort([r["t_detect"] for r in rs if r["tumor"]])
            surv = 1 - np.arange(1, len(times) + 1) / len(rs)
            ax.step(np.r_[0, times, n_gens], np.r_[1, surv, surv[-1] if len(surv) else 1],
                    where="post", color=COND_COLORS[c],
                    label=f"{c} ({len(times)}/{len(rs)} tumors)")
        ax.axvspan(0, dev_end, color="orange", alpha=0.12, label="development")
        ax.set(xlim=(0, n_gens), ylim=(-0.02, 1.02), title=title_of(name),
               xlabel="generation", ylabel="tumor-free fraction")
        ax.legend(fontsize=7, loc="lower left")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{prefix}_fig1_survival.png", dpi=200)
    plt.close(fig)
    print(f"saved {prefix}_fig1_survival.png")

    # Figure 2: P(tumor) with 95% CI, plus lesions that regressed
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    xpos = np.arange(len(names))
    for k, c in enumerate(conds):
        for i, name in enumerate(names):
            s = row_for(name, c)
            if s is None:
                continue
            xx = i + offset(k)
            axes[0].bar(xx, s["p_tumor"], width=width, color=COND_COLORS[c])
            axes[0].errorbar(xx, s["p_tumor"], yerr=[[s["p_tumor"] - s["ci_low"]],
                                                     [s["ci_high"] - s["p_tumor"]]],
                             color="k", capsize=3, lw=1)
            axes[1].bar(xx, s["lesions"] / s["n"], width=width, color=COND_COLORS[c], alpha=0.35)
            axes[1].bar(xx, s["tumors"] / s["n"], width=width, color=COND_COLORS[c])
    handles = [plt.Rectangle((0, 0), 1, 1, color=COND_COLORS[c]) for c in conds]
    axes[0].legend(handles, conds, fontsize=8)
    for ax in axes:
        ax.set_xticks(xpos, [title_of(n) for n in names], rotation=20, ha="right")
    axes[0].set(ylabel="P(persistent tumor)", ylim=(0, 1.05),
                title="Tumor probability (95% Wilson intervals)")
    axes[1].set(ylabel="fraction of tissues", ylim=(0, 1.05),
                title="Lesions (light) vs persistent tumors (dark): the gap regressed")
    fig.tight_layout()
    fig.savefig(f"{prefix}_fig2_probability.png", dpi=200)
    plt.close(fig)
    print(f"saved {prefix}_fig2_probability.png")

    # Figure 3: events needed vs age at diagnosis
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    markers = {"sporadic": "o", "hereditary": "s", "mosaic": "^"}
    for i, s in enumerate(rows):
        if s["median_t"] is None:
            continue
        ax.scatter(s["median_t"], s["mean_somatic"], s=40 + 25 * s["tumors"],
                   marker=markers[s["condition"]], color=COND_COLORS[s["condition"]], alpha=0.8)
        ax.annotate(title_of(s["cancer"]), (s["median_t"], s["mean_somatic"]), fontsize=7,
                    xytext=(5, 4 if i % 2 else -10), textcoords="offset points")
    ax.axvspan(0, dev_end, color="orange", alpha=0.12, label="development")
    ax.set(xlabel="median detection generation", ylabel="mean somatic drivers per tumor",
           title="Events needed vs age at diagnosis\n(circles sporadic, squares hereditary, "
                 "triangles mosaic; size ~ number of tumors)")
    ax.text(0.99, 0.01, "rates are scaled; compare orderings, not magnitudes",
            transform=ax.transAxes, ha="right", fontsize=6, color="gray")
    fig.tight_layout()
    fig.savefig(f"{prefix}_fig3_events_vs_age.png", dpi=200)
    plt.close(fig)
    print(f"saved {prefix}_fig3_events_vs_age.png")

    # Figure 4: gallery of final tissues (one tumor per cancer and condition)
    pairs = [(n, c) for n in names for c in conds
             if any(r["cancer"] == n and r["condition"] == c for r in results)]
    fig, axes = plt.subplots(1, len(pairs), figsize=(2.8 * len(pairs), 3.3), squeeze=False)
    for ax, (n, c) in zip(axes.ravel(), pairs):
        rs = [r for r in results if r["cancer"] == n and r["condition"] == c]
        ex = next((r for r in rs if r["tumor"]), rs[0])
        img = np.where(ex["final_grid"] == 1, ex["final_x"], np.nan)
        ax.imshow(img, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax.contour(ex["initial_niche"], levels=[0.5], colors="w", linewidths=0.6,
                   linestyles=":")
        ax.contour(ex["final_niche"], levels=[0.5], colors="w", linewidths=0.8)
        ax.set_title(f"{title_of(n)}\n{c}{', tumor' if ex['tumor'] else ''}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Final tissues (color = differentiation x: dark stem, yellow terminal; "
                 "solid = final niche, dotted = initial)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{prefix}_fig4_tissues.png", dpi=200)
    plt.close(fig)
    print(f"saved {prefix}_fig4_tissues.png")

    # Figure 5: the funnel -- transformed clones born, expanded, and tumors, per tissue
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    stages = [("transformed_per_run", 0.25, "transformed clones born"),
              ("expanded_per_run", 0.55, f"... reached {conv_size} cells"),
              (None, 1.0, "... became the persistent tumor")]
    for k, c in enumerate(conds):
        for i, name in enumerate(names):
            s = row_for(name, c)
            if s is None:
                continue
            for key, alpha, _ in stages:
                v = s[key] if key else s["tumors"] / s["n"]
                if v > 0:                                   # zero has no place on a log axis
                    ax.bar(i + offset(k), v, width=width, color=COND_COLORS[c], alpha=alpha)
            if s["conversion"] is not None:
                ax.text(i + offset(k), s["transformed_per_run"] * 1.15,
                        f"{s['conversion']:.2f}", ha="center", fontsize=6)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 3 * max([s["transformed_per_run"] for s in rows] + [1.0]))
    ax.set_xticks(xpos, [title_of(n) for n in names], rotation=20, ha="right")
    ax.set(ylabel="per tissue (log scale)",
           title="From transformation to tumor, per tissue\n"
                 "(light: transformed, mid: expanded, dark: tumor; number = tumors / transformed)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COND_COLORS[c]) for c in conds]
    handles += [plt.Rectangle((0, 0), 1, 1, color="gray", alpha=a) for _, a, _ in stages]
    ax.legend(handles, conds + [lab for _, _, lab in stages], fontsize=7,
              loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(f"{prefix}_fig5_funnel.png", dpi=200)
    plt.close(fig)
    print(f"saved {prefix}_fig5_funnel.png")

    # Figure 6: when the tumor clone was born vs when it was detected
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for c in conds:
        rs = [r for r in results if r["condition"] == c and r["tumor"]
              and r["tumor_clone_birth"] is not None]
        ax.scatter([r["tumor_clone_birth"] for r in rs], [r["t_detect"] for r in rs],
                   color=COND_COLORS[c], marker=markers[c], alpha=0.7, label=c)
    ax.plot([0, n_gens], [0, n_gens], color="gray", lw=0.8, ls=":")
    ax.axvspan(0, dev_end, color="orange", alpha=0.12, label="development")
    ax.set(xlim=(0, n_gens), ylim=(0, n_gens), xlabel="tumor clone born (generation)",
           ylabel="tumor detected (generation)",
           title="Origin vs detection: distance above the diagonal = latency")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{prefix}_fig6_origin_vs_detection.png", dpi=200)
    plt.close(fig)
    print(f"saved {prefix}_fig6_origin_vs_detection.png")

    # Figure 7: the self-organized niche -- initial vs final activator field for the run with the
    # largest niche change, and niche area over time for every cancer and condition
    if not any(r["initial_u"] is not None for r in results):
        return
    # example: the run that ended with the most secreting cells (ties: largest niche change)
    ex = max(results, key=lambda r: (r["n_secreting"], r["niche_gain"] + r["niche_loss"]))
    fig = plt.figure(figsize=(14, 4.2))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.6])
    vmax = max(ex["initial_u"].max(), ex["final_u"].max())
    for k, (key, label) in enumerate([("initial_u", "initial"), ("final_u", "final")]):
        ax = fig.add_subplot(gs[k])
        im = ax.imshow(ex[key], cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
        ax.contour(ex[key] > niche_threshold, levels=[0.5], colors="c", linewidths=0.8)
        ax.set_title(f"activator u, {label}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax = fig.add_subplot(gs[2])
    secreting = np.array(build_table(CANCERS[ex["cancer"]]))[ex["final_genotype"]] & NICHE_ESCAPE
    img = np.where(ex["final_grid"] == 1, np.where(secreting > 0, 1.0, 0.35), np.nan)
    ax.imshow(img, cmap="Greens", vmin=0, vmax=1, interpolation="nearest")
    ax.contour(ex["initial_niche"], levels=[0.5], colors="gray", linewidths=0.6, linestyles=":")
    ax.contour(ex["final_niche"], levels=[0.5], colors="k", linewidths=0.8)
    ax.set_title(f"{title_of(ex['cancer'])} {ex['condition']} seed {ex['seed']}\n"
                 f"dark = secreting ({ex['n_secreting']}); "
                 f"niche +{ex['niche_gain']}/-{ex['niche_loss']}",
                 fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    ax = fig.add_subplot(gs[3])
    styles = ["-", "--", ":", "-."]
    for i, name in enumerate(names):
        for c in conds:
            rs = [r for r in results if r["cancer"] == name and r["condition"] == c
                  and len(r["hist"].get("niche_area", [])) == n_gens]
            if not rs:
                continue
            area = np.mean([r["hist"]["niche_area"] for r in rs], axis=0)
            ax.plot(area, color=COND_COLORS[c], ls=styles[i % len(styles)], lw=1,
                    label=f"{title_of(name)}, {c}")
    ax.axvspan(0, dev_end, color="orange", alpha=0.12)
    ax.set(xlabel="generation", ylabel="niche area (sites)", title="Mean niche area over time")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(f"{prefix}_fig7_niche.png", dpi=200)
    plt.close(fig)
    print(f"saved {prefix}_fig7_niche.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--gens", type=int, default=2000)
    parser.add_argument("--threshold", type=int, default=600)
    parser.add_argument("--only", nargs="+", default=None, help="subset of cancers")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--mutator", type=float, default=mutator_factor,
                        help="instability strength k (1 = off)")
    parser.add_argument("--het", type=float, default=het_fraction,
                        help="heterozygote effect, 0 = recessive, 1 = dominant")
    parser.add_argument("--lethal", type=float, default=lethal_rate,
                        help="lethal-mutation rate per division (0 = instability is free)")
    parser.add_argument("--immune", type=float, default=immune,
                        help="immune kill per somatic driver per step (0 = off)")
    parser.add_argument("--mosaic", type=float, default=mosaic_fraction,
                        help="run a mosaic condition with this founder fraction (0 = off)")
    parser.add_argument("--niche", choices=["turing", "disk"], default=niche_mode)
    parser.add_argument("--escape", choices=["autocrine", "rule"], default=escape_mode)
    parser.add_argument("--autocrine", type=float, default=autocrine_rate,
                        help="activator secretion per NICHE_ESCAPE cell")
    parser.add_argument("--tag", default="turing", help="prefix for output files")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    figs, data = os.path.join(here, "..", "figs"), os.path.join(here, "..", "data")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(data, exist_ok=True)

    mutator_factor, het_fraction, lethal_rate = args.mutator, args.het, args.lethal
    immune, mosaic_fraction = args.immune, args.mosaic
    niche_mode, escape_mode, autocrine_rate = args.niche, args.escape, args.autocrine
    tag = (f"{args.tag}_{niche_mode}_{escape_mode}"
           + (f"{autocrine_rate:g}" if escape_mode == "autocrine" else "")
           + f"_k{mutator_factor:g}_c{lethal_rate:g}_h{het_fraction:g}")
    if immune > 0:
        tag += f"_i{immune:g}"
    if mosaic_fraction > 0:
        tag += f"_m{mosaic_fraction:g}"
    print(f"turing version: niche = {niche_mode}, escape = {escape_mode} "
          f"(autocrine {autocrine_rate:g}), k = {mutator_factor:g}, lethal = {lethal_rate:g}, "
          f"het = {het_fraction:g}, immune = {immune:g}, mosaic = {mosaic_fraction:g}; "
          f"outputs tagged {tag}")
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
