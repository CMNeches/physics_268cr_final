#!/usr/bin/env python3

# import packages
import argparse
import csv
import glob
import math
import os
from collections import defaultdict

import numpy as np

LOG_FALLBACK = {
    ("refined", "retinoblastoma"): {"sporadic": (1, 10), "hereditary": (10, 10)},
    ("refined", "ewing"): {"sporadic": (6, 10), "hereditary": (9, 10)},
}


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def fisher_exact(a, b, c, d):
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d

    def prob(x):
        return math.comb(r1, x) * math.comb(r2, c1 - x) / math.comb(n, c1)

    p_obs = prob(a)
    lo, hi = max(0, c1 - r2), min(r1, c1)
    return min(1.0, sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p_obs * (1 + 1e-9)))


def mann_whitney(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0 or len(y) == 0:
        return float("nan"), float("nan")
    try:
        from scipy.stats import mannwhitneyu
        res = mannwhitneyu(x, y, alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except ImportError:
        pass
    allv = np.concatenate([x, y])
    order = allv.argsort()
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):                     # average ranks over ties
        ranks[allv == v] = ranks[allv == v].mean()
    n1, n2 = len(x), len(y)
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    _, counts = np.unique(allv, return_counts=True)
    n = n1 + n2
    var = n1 * n2 / 12 * ((n + 1) - (counts ** 3 - counts).sum() / (n * (n - 1)))
    if var <= 0:
        return u, 1.0
    zval = (abs(u - n1 * n2 / 2) - 0.5) / math.sqrt(var)
    return u, math.erfc(zval / math.sqrt(2))


def holm(pvals):
    valid = [i for i, p in enumerate(pvals) if not math.isnan(p)]
    m = len(valid)
    order = sorted(valid, key=lambda i: pvals[i])
    adj, running = [float("nan")] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def to_num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def model_of(row):
    if row.get("niche_mode"):
        return f"turing_{row['niche_mode']}_{row.get('escape_mode', '')}"
    if "transformed_born" in row:
        return "refined"
    return "older"


def spec_of(row):
    m = model_of(row)
    k = to_num(row.get("mutator_factor"))
    c = to_num(row.get("lethal_rate"))
    return (m, k, c)


def load_all(data_dirs):
    best = {}
    for d in data_dirs:
        for path in sorted(glob.glob(os.path.join(d, "*_runs.csv"))):
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
            groups = defaultdict(list)
            for r in rows:
                if r.get("cancer") and r.get("condition"):
                    groups[(spec_of(r), r["cancer"])].append(r)
            for key, rs in groups.items():
                if key not in best or len(rs) > len(best[key][1]):
                    best[key] = (path, rs)
    out = defaultdict(dict)
    for (spec, cancer), (path, rs) in best.items():
        out[spec][cancer] = (path, rs)
    return out


def find(sets, cancer, model, k=None, cost=None):
    for spec, cancers in sets.items():
        m, kk, cc = spec
        if m != model or cancer not in cancers:
            continue
        if k is not None and (kk is None or abs(kk - k) > 1e-9):
            continue
        if cost is not None and (cc is None or abs(cc - cost) > 1e-9):
            continue
        return cancers[cancer]
    return None, None

def is_tumor(r):
    return str(r.get("tumor", "0")).strip() in ("1", "True", "true")


def fusion_negative(r):
    return is_tumor(r) and "PAX3-FOXO1" not in (r.get("tumor_genotype") or "")


def by_condition(rows, cond):
    return [r for r in rows if r["condition"] == cond]


def niche_change(r):
    g, l = to_num(r.get("niche_gain")), to_num(r.get("niche_loss"))
    return None if g is None or l is None else g + l


def niche_erased(r):
    """Final niche area below half of the initial area (initial = final + loss - gain)."""
    f, g, l = (to_num(r.get(k)) for k in ("niche_area_final", "niche_gain", "niche_loss"))
    if None in (f, g, l):
        return None
    initial = f + l - g
    return initial > 0 and f < 0.5 * initial


def describe(label, path, rows, cancer):
    out = []
    for cond in ("sporadic", "hereditary", "mosaic"):
        rs = by_condition(rows, cond)
        if not rs:
            continue
        tum = [r for r in rs if is_tumor(r)]
        p, lo, hi = wilson(len(tum), len(rs))
        t = [to_num(r.get("t_detect")) for r in tum if to_num(r.get("t_detect")) is not None]
        drv = [to_num(r.get("n_somatic_drivers")) for r in tum
               if to_num(r.get("n_somatic_drivers")) is not None]
        row = dict(run_set=label, file=os.path.basename(path), cancer=cancer, condition=cond,
                   n=len(rs), tumors=len(tum), p_tumor=p, ci_low=lo, ci_high=hi,
                   median_t=float(np.median(t)) if t else None,
                   mean_drivers=float(np.mean(drv)) if drv else None)
        if cancer == "rhabdomyosarcoma":
            fn = sum(fusion_negative(r) for r in tum)
            row["fusion_negative"] = f"{fn}/{len(tum)}"
        tb = [to_num(r.get("transformed_born")) for r in rs if r.get("transformed_born")]
        if tb:
            row["transformed_per_run"] = float(np.mean(tb))
        nc = [niche_change(r) for r in rs if niche_change(r) is not None]
        if nc:
            row["median_niche_change"] = float(np.median(nc))
            row["niche_erased"] = f"{sum(bool(niche_erased(r)) for r in rs)}/{len(rs)}"
        out.append(row)
    return out


def prop_test(name, k1, n1, k2, n2, what):
    p1, p2 = (k1 / n1 if n1 else float("nan")), (k2 / n2 if n2 else float("nan"))
    p = fisher_exact(k1, n1 - k1, k2, n2 - k2) if n1 and n2 else float("nan")
    return dict(comparison=name, measure=what, group_a=f"{k1}/{n1} ({p1:.2f})",
                group_b=f"{k2}/{n2} ({p2:.2f})", test="Fisher exact", p=p)


def rank_test(name, x, y, what):
    _, p = mann_whitney(x, y)
    fmt = lambda v: f"median {np.median(v):.0f} (n={len(v)})" if len(v) else "n=0"
    return dict(comparison=name, measure=what, group_a=fmt(x), group_b=fmt(y),
                test="Mann-Whitney U", p=p)


def counts(rows, cond, pred=is_tumor, among=None):
    rs = by_condition(rows, cond)
    if among is not None:
        rs = [r for r in rs if among(r)]
    return sum(pred(r) for r in rs), len(rs)


def times(rows, cond):
    return [to_num(r["t_detect"]) for r in by_condition(rows, cond)
            if is_tumor(r) and to_num(r.get("t_detect")) is not None]


def build_comparisons(sets, notes):
    primary, secondary = [], []

    def rows_for(cancer, model, k=None, cost=None, required=True):
        path, rows = find(sets, cancer, model, k, cost)
        if rows is None and required:
            notes.append(f"missing run set: {cancer}, {model}, k={k}, cost={cost}")
        return rows

    # P1 retinoblastoma: sporadic vs hereditary tumor probability
    # retinoblastoma has no instability, so every model version gives identical runs:
    # use whichever version has the most runs
    candidates = [rows_for("retinoblastoma", m, required=False) for m in ("refined", "older")]
    candidates = [c for c in candidates if c]
    rb = max(candidates, key=len) if candidates else None
    if rb:
        primary.append(prop_test("Retinoblastoma: sporadic vs hereditary",
                                 *counts(rb, "sporadic"), *counts(rb, "hereditary"),
                                 "P(tumor)"))
    else:
        fb = LOG_FALLBACK[("refined", "retinoblastoma")]
        primary.append(prop_test("Retinoblastoma: sporadic vs hereditary [from log]",
                                 *fb["sporadic"], *fb["hereditary"], "P(tumor)"))
        notes.append("retinoblastoma counts taken from the run log (no CSV found)")

    # RMS run sets
    rms20 = rows_for("rhabdomyosarcoma", "refined", k=20, cost=0.005)
    rms1 = rows_for("rhabdomyosarcoma", "refined", k=1, cost=0.005)
    rms_free = rows_for("rhabdomyosarcoma", "refined", k=20, cost=0.0)

    if rms20:
        # P2 route: fusion-negative share among tumors, sporadic vs hereditary
        primary.append(prop_test("RMS (k=20): sporadic vs hereditary",
                                 *counts(rms20, "sporadic", fusion_negative, is_tumor),
                                 *counts(rms20, "hereditary", fusion_negative, is_tumor),
                                 "fusion-negative share of tumors"))
        secondary.append(prop_test("RMS (k=20): sporadic vs hereditary",
                                   *counts(rms20, "sporadic"), *counts(rms20, "hereditary"),
                                   "P(tumor)"))
        secondary.append(rank_test("RMS (k=20): sporadic vs hereditary",
                                   times(rms20, "sporadic"), times(rms20, "hereditary"),
                                   "detection generation"))
    if rms20 and rms1:
        # P3, P4 instability on vs off, hereditary
        primary.append(prop_test("RMS hereditary: k=1 vs k=20",
                                 *counts(rms1, "hereditary"), *counts(rms20, "hereditary"),
                                 "P(tumor)"))
        primary.append(prop_test("RMS hereditary: k=1 vs k=20",
                                 *counts(rms1, "hereditary", fusion_negative, is_tumor),
                                 *counts(rms20, "hereditary", fusion_negative, is_tumor),
                                 "fusion-negative share of tumors"))
        secondary.append(rank_test("RMS hereditary: k=1 vs k=20",
                                   times(rms1, "hereditary"), times(rms20, "hereditary"),
                                   "detection generation"))
    if rms20 and rms_free:
        secondary.append(prop_test("RMS hereditary: cost (c=0.005) vs free (c=0)",
                                   *counts(rms20, "hereditary"), *counts(rms_free, "hereditary"),
                                   "P(tumor)"))
        secondary.append(prop_test("RMS hereditary: cost (c=0.005) vs free (c=0)",
                                   *counts(rms20, "hereditary", fusion_negative, is_tumor),
                                   *counts(rms_free, "hereditary", fusion_negative, is_tumor),
                                   "fusion-negative share of tumors"))

    # P5 Turing niche: autocrine vs rule control
    auto = rows_for("rhabdomyosarcoma", "turing_turing_autocrine")
    rule = rows_for("rhabdomyosarcoma", "turing_turing_rule")
    if auto and rule:
        xa = [niche_change(r) for r in auto if niche_change(r) is not None]
        xr = [niche_change(r) for r in rule if niche_change(r) is not None]
        primary.append(rank_test("Turing niche: rule control vs autocrine",
                                 xr, xa, "niche sites changed (gain + loss)"))
        ea = [r for r in auto if niche_erased(r) is not None]
        er = [r for r in rule if niche_erased(r) is not None]
        secondary.append(prop_test("Turing niche: rule control vs autocrine",
                                   sum(bool(niche_erased(r)) for r in er), len(er),
                                   sum(bool(niche_erased(r)) for r in ea), len(ea),
                                   "niche erased (final < half of initial)"))
        for cond in ("sporadic", "hereditary"):
            secondary.append(prop_test(f"Turing niche ({cond}): rule control vs autocrine",
                                       *counts(rule, cond), *counts(auto, cond), "P(tumor)"))

    # P6 Ewing null result
    ew = rows_for("ewing", "refined", k=20, cost=0.005, required=False)
    if ew:
        primary.append(prop_test("Ewing: sporadic vs hereditary",
                                 *counts(ew, "sporadic"), *counts(ew, "hereditary"), "P(tumor)"))
    else:
        fb = LOG_FALLBACK[("refined", "ewing")]
        primary.append(prop_test("Ewing: sporadic vs hereditary [from log]",
                                 *fb["sporadic"], *fb["hereditary"], "P(tumor)"))
        notes.append("Ewing counts taken from the run log (no CSV found)")

    for row, adj in zip(primary, holm([r["p"] for r in primary])):
        row["p_holm"] = adj
    return primary, secondary


def fmt_p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    return f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}"


def tex_escape(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write_outputs(primary, secondary, desc, data_dir, alpha):
    keys = ["comparison", "measure", "group_a", "group_b", "test", "p", "p_holm"]
    with open(os.path.join(data_dir, "stats_primary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys + ["significant"])
        w.writeheader()
        for r in primary:
            sig = "" if math.isnan(r["p_holm"]) else r["p_holm"] < alpha
            w.writerow({**{k: r.get(k) for k in keys}, "significant": sig})
        for r in secondary:
            w.writerow({**{k: r.get(k) for k in keys}, "p_holm": "", "significant": ""})
    dkeys = ["run_set", "file", "cancer", "condition", "n", "tumors", "p_tumor", "ci_low",
             "ci_high", "median_t", "mean_drivers", "fusion_negative", "transformed_per_run",
             "median_niche_change", "niche_erased"]
    with open(os.path.join(data_dir, "stats_descriptive.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=dkeys)
        w.writeheader()
        for r in desc:
            w.writerow({k: r.get(k, "") for k in dkeys})

    lines = [r"% Generated by stats.py. Needs \usepackage{booktabs}.",
             r"\begin{table}[t]",
             rf"\caption{{Primary comparisons, Holm--Bonferroni adjusted across the "
             rf"{sum(not math.isnan(r['p']) for r in primary)} tests ($\alpha = {alpha}$). "
             r"Proportions: two-sided Fisher exact "
             r"test; detection times and niche change: two-sided Mann--Whitney $U$.}",
             r"\label{tab:stats}", r"\footnotesize",
             r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
             r"Comparison (A vs B) & Measure & A & B & $p$ & $p_\text{Holm}$ \\", r"\midrule"]
    for r in primary:
        lines.append(" & ".join(tex_escape(x) for x in
                                [r["comparison"], r["measure"], r["group_a"], r["group_b"],
                                 fmt_p(r["p"]), fmt_p(r["p_holm"])]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(os.path.join(data_dir, "stats_tables.tex"), "w") as f:
        f.write("\n".join(lines))


def print_table(title, rows, keys, widths):
    print(f"\n{title}")
    print("  ".join(k.ljust(w)[:w] for k, w in zip(keys, widths)))
    for r in rows:
        vals = [fmt_p(r.get(k)) if k.startswith("p") and k != "p_tumor" else r.get(k, "")
                for k in keys]
        vals = [f"{v:.2f}" if isinstance(v, float) else ("" if v is None else str(v))
                for v in vals]
        print("  ".join(v.ljust(w)[:w] for v, w in zip(vals, widths)))


def run_tests():
    assert abs(fisher_exact(1, 9, 10, 0) - 1.1e-4) < 2e-5, fisher_exact(1, 9, 10, 0)
    assert abs(fisher_exact(6, 4, 9, 1) - 0.303) < 0.01, fisher_exact(6, 4, 9, 1)
    assert fisher_exact(5, 5, 5, 5) == 1.0
    p, lo, hi = wilson(10, 10)
    assert p == 1 and abs(lo - 0.722) < 0.002 and abs(hi - 1) < 1e-9
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06], holm([0.01, 0.04, 0.03])
    h = holm([0.01, float("nan"), 0.04])
    assert h[0] == 0.02 and math.isnan(h[1]) and h[2] == 0.04, h
    _, pm = mann_whitney([1, 2, 3, 4, 5], [6, 7, 8, 9, 10])
    assert pm < 0.02, pm
    print("all tests passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--data", default=os.path.join(here, "..", "data"))
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    run_tests()

    dirs = [args.data] + [d for d in glob.glob(os.path.join(args.data, "*")) if os.path.isdir(d)]
    sets = load_all(dirs)
    print("run sets found:")
    for spec, cancers in sorted(sets.items(), key=lambda kv: str(kv[0])):
        for cancer, (path, rows) in sorted(cancers.items()):
            print(f"  {spec[0]:24s} k={spec[1]} cost={spec[2]}  {cancer:17s} "
                  f"{len(rows):3d} runs  ({os.path.relpath(path, args.data)})")

    notes = []
    primary, secondary = build_comparisons(sets, notes)
    desc = []
    for spec, cancers in sorted(sets.items(), key=lambda kv: str(kv[0])):
        label = f"{spec[0]} k={spec[1]:g} c={spec[2]:g}" if spec[1] is not None else spec[0]
        for cancer, (path, rows) in sorted(cancers.items()):
            desc += describe(label, path, rows, cancer)

    print_table("PRIMARY (Holm-adjusted)", primary,
                ["comparison", "measure", "group_a", "group_b", "p", "p_holm"],
                [40, 34, 22, 22, 8, 8])
    print_table("SECONDARY (unadjusted, report as descriptive)", secondary,
                ["comparison", "measure", "group_a", "group_b", "p"], [44, 38, 22, 22, 8])
    print_table("DESCRIPTIVE", desc,
                ["run_set", "cancer", "condition", "n", "tumors", "p_tumor", "ci_low",
                 "ci_high", "median_t", "mean_drivers", "fusion_negative",
                 "median_niche_change", "niche_erased"],
                [26, 16, 10, 4, 6, 7, 6, 7, 8, 7, 8, 7, 7])
    for n in notes:
        print(f"NOTE: {n}")
    write_outputs(primary, secondary, desc, args.data, args.alpha)
    print(f"\nsaved stats_primary.csv, stats_descriptive.csv, stats_tables.tex in {args.data}")
