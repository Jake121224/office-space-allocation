#!/usr/bin/env python3
"""
analyse_results.py: analysis of the experimental results.

Reads the raw data in experiment_results/ and produces the three things Chapter
7 needs:

  1. summary tables: mean, best, worst, standard deviation, time and number of
     feasible runs for each (instance, algorithm)
  2. statistical tests: paired Wilcoxon signed-rank tests, to tell whether a
     difference between two algorithms is more than luck
  3. convergence plots: cumulative evaluations against the best penalty so far

Usage:

    cd "final code"
    python3 analyse_results.py                     # the main table
    python3 analyse_results.py --protocol native   # the secondary table

Everything is written to experiment_results/analysis/:
    summary_<protocol>.md       summary table in markdown
    summary_<protocol>.csv      the same in CSV
    wilcoxon_<protocol>.md      the test results
    convergence_<instance>.png  one convergence plot per instance

On the choice of test. Wilcoxon signed-rank is used rather than a t test for two
reasons. First, results from metaheuristics are usually not normally
distributed, so the t test's assumption does not hold. Second, with only ten
runs a test of normality is not reliable either. Wilcoxon is non-parametric and
assumes nothing about the shape of the distribution.

The test is paired rather than independent because the experimental design gives
all algorithms the same initial solution within a given run index. Pairing
removes the variation the initial solution contributes and makes a difference
between algorithms easier to detect.
"""

import argparse
import csv
import os
import statistics
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "experiment_results")
OUT_DIR = os.path.join(RESULTS_DIR, "analysis")

ALG_ORDER = ["IIA", "SA", "GA", "IGA", "IGA-Fixed",
             "IGA-NormOnly", "IGA-PenOnly",
             "ABC", "HS",
             "LNS", "ALNS", "LNS-tuned", "ALNS-tuned"]

# The ablation variants exist only to separate IGA-Fixed's two changes; they are
# not candidate algorithms. The budget sensitivity analysis asks which algorithm
# is better, and including them would shift every other algorithm's mean rank
# and create rank swaps that have nothing to do with that question, so they are
# left out of the ranking. The other analyses (summary tables, Wilcoxon) treat
# each algorithm separately and are unaffected.
ABLATION_VARIANTS = {"IGA-NormOnly", "IGA-PenOnly"}

# the four groups of comparisons discussed in the dissertation, each answering
# one question
KEY_COMPARISONS = [
    ("SA", "IIA", "which of the two single-solution algorithms is better"),
    ("SA", "IGA", "single-solution against population, best against best"),
    ("IGA", "GA", "do Zhang's improvements actually work"),
    ("IGA-Fixed", "IGA", "does correcting the defects improve performance"),
    ("SA", "ABC", "single-solution against artificial bee colony"),
    ("SA", "HS", "single-solution against harmony search"),
    ("SA", "LNS", "small neighbourhood against large neighbourhood"),
    ("ALNS", "LNS", "does adaptive operator selection help"),
    ("LNS", "IGA", "large neighbourhood search against the best population algorithm"),
    ("IGA-NormOnly", "IGA", "net effect of the normalisation fix alone"),
    ("IGA-PenOnly", "IGA", "net effect of the adaptive penalty alone"),
    ("IGA-Fixed", "IGA-NormOnly", "adding the penalty on top of the normalisation fix"),
    ("IGA-Fixed", "IGA-PenOnly", "adding the normalisation fix on top of the penalty"),
    ("LNS-tuned", "LNS", "does retuning improve LNS"),
    ("SA", "LNS-tuned", "does the tuned LNS catch up with SA"),
]


# [NEW] the comparisons declared in advance. Correction for multiple comparisons
# is applied within this family only.
# The reason: with eight instances the smallest two-sided p Wilcoxon can return
# is 2/2^8 = 0.0078, and Holm across all thirteen tests would put the smallest
# threshold at 0.05/13 = 0.0038, which no test could pass. The correction would
# then amount to declaring everything non-significant. Following García et al.
# (2010), the dissertation's central claims are declared as the primary family
# and the rest are reported as exploratory, with uncorrected p values.
# Three distinct research questions make up the primary family.
PRIMARY_COMPARISONS = [
    ("SA", "IGA"),          # do single-solution methods beat population methods
    ("SA", "LNS-tuned"),    # does large neighbourhood search catch up with local search
    ("IGA-Fixed", "IGA"),   # does correcting the defect improve performance
]

# the four ablation comparisons form a family of their own and are corrected
# separately. They follow up on the main conclusion rather than asking
# independent research questions, which is where García et al. (2010) recommend
# correcting within the family.
ABLATION_FAMILY = [
    ("IGA-NormOnly", "IGA"),
    ("IGA-PenOnly", "IGA"),
    ("IGA-Fixed", "IGA-NormOnly"),
    ("IGA-Fixed", "IGA-PenOnly"),
]


def holm(pvalues: list[float]) -> list[float]:
    """[NEW] Holm-Bonferroni step-down correction; returns corrected p values in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvalues[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


def instance_level_stats(rows: list[dict], protocol: str) -> None:
    """
        [NEW] Analysis with the problem instance as the unit.

        Why this layer is needed. The first version fed all 8 instances x 10 runs =
        80 observations into Wilcoxon together. But ten runs on one instance are
        repeated random observations of the same benchmark problem, not ten
        independent problems: running each instance a few more times drives the p
        value down by orders of magnitude without adding a single problem. Demšar
        (2006) argues for blocking on the data set, here the instance, which is also
        the position taken where he is cited in Section 2.6.

        So this function averages the ten runs within each instance, giving eight
        observations per algorithm, then applies the Friedman test and paired
        Wilcoxon, with Holm correction inside the primary family declared above. The
        run-level results are still reported, but as description rather than
        inference.
        """
    from scipy.stats import friedmanchisquare
    algs = [a for a in ALG_ORDER if any(r["algorithm"] == a for r in rows)]
    insts = sorted({r["instance"] for r in rows})
    mean = {}
    for a in algs:
        for i in insts:
            v = [float(r["penalty"]) for r in rows
                 if r["algorithm"] == a and r["instance"] == i]
            if v:
                mean[(i, a)] = sum(v) / len(v)

    out = [f"# Instance-level analysis, {protocol} protocol", ""]
    out.append("The unit is the problem instance: the ten runs on each instance are "
               "averaged first, and the comparison is then made across instances. "
               "This is what Demsar (2006) recommends.")
    out.append("")

    # Friedman: candidate algorithms only, ablation variants excluded
    cand = [a for a in algs if a not in ABLATION_VARIANTS]
    full = [a for a in cand if all((i, a) in mean for i in insts)]
    if len(full) >= 3:
        cols = [[mean[(i, a)] for i in insts] for a in full]
        stat, p = friedmanchisquare(*cols)
        out += ["## Friedman omnibus test", "",
                f"{len(full)} candidate algorithms x {len(insts)} instances: "
                f"chi2 = {stat:.2f}, p = {p:.3g}", ""]
        cols7 = [[mean[(i, a)] for i in insts if i != "game"] for a in full]
        if len(insts) > 1:
            s7, p7 = friedmanchisquare(*cols7)
            out.append(f"excluding the toy instance game ({len(insts)-1} instances): "
                       f"chi2 = {s7:.2f}, p = {p7:.3g}")
            out.append("")

    # paired Wilcoxon
    rec = []
    for a, b, question in KEY_COMPARISONS:
        if not all((i, a) in mean and (i, b) in mean for i in insts):
            continue
        x = [mean[(i, a)] for i in insts]
        y = [mean[(i, b)] for i in insts]
        d = [u - v for u, v in zip(x, y)]
        if all(abs(t) < 1e-12 for t in d):
            rec.append((a, b, question, float("nan"), sum(1 for t in d if t < 0)))
            continue
        p = wilcoxon(x, y).pvalue
        rec.append((a, b, question, p, sum(1 for t in d if t < 0)))

    adjmap, fam = {}, {}
    for name, family in [("primary", PRIMARY_COMPARISONS), ("ablation", ABLATION_FAMILY)]:
        members = [r for r in rec if (r[0], r[1]) in family and r[3] == r[3]]
        if not members:
            continue
        for r, v in zip(members, holm([r[3] for r in members])):
            adjmap[(r[0], r[1])] = v
            fam[(r[0], r[1])] = name

    out += ["## Paired comparisons (unit = instance, n = %d)" % len(insts), "",
            "| Comparison | Question | Instances where the first is better | p | Holm-adjusted | Family |",
            "|---|---|---|---|---|---|"]
    for a, b, q, p, wins in rec:
        key = (a, b)
        pa = f"{adjmap[key]:.4g}" if key in adjmap else "-"
        ps = "-" if p != p else f"{p:.4g}"
        out.append(f"| {a} vs {b} | {q} | {wins}/{len(insts)} | {ps} | {pa} | "
                   f"{fam.get(key, 'exploratory')} |")
    out += ["",
            "Holm correction is applied within families: the primary family holds three "
            "distinct research questions and the ablation family four follow-up "
            "questions. Exploratory comparisons report uncorrected p values and should "
            "be read with that in mind. With eight instances the smallest two-sided p "
            "Wilcoxon can return is 0.0078, so this level of analysis has limited power, "
            "and the consistency of direction (how many instances favour the first "
            "algorithm) matters as much as the p value."]

    path = os.path.join(OUT_DIR, f"instance_level_{protocol}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(f"instance-level analysis written to {path}")


def load_rows(protocol: str) -> list[dict]:
    path = os.path.join(RESULTS_DIR, f"raw_results_{protocol}.csv")
    if not os.path.isfile(path):
        raise SystemExit(f"{path} not found; run run_experiments.py first")
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# 1. summary tables

def build_summary(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["instance"], r["algorithm"])].append(r)

    summary = []
    for (inst, alg), rs in groups.items():
        pen = np.array([float(r["penalty"]) for r in rs])
        tim = np.array([float(r["time"]) for r in rs])
        summary.append({
            "instance": inst,
            "algorithm": alg,
            "runs": len(rs),
            "mean": pen.mean(),
            "best": pen.min(),
            "worst": pen.max(),
            "std": pen.std(ddof=1) if len(pen) > 1 else 0.0,
            "time": tim.mean(),
            "feasible": sum(1 for r in rs if r["feasible"] == "1"),
        })
    summary.sort(key=lambda s: (s["instance"],
                                ALG_ORDER.index(s["algorithm"])
                                if s["algorithm"] in ALG_ORDER else 99))
    return summary


def write_summary(summary: list[dict], protocol: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    # CSV
    with open(os.path.join(OUT_DIR, f"summary_{protocol}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "algorithm", "runs", "mean_penalty", "best",
                    "worst", "std", "mean_time_s", "feasible_runs"])
        for s in summary:
            w.writerow([s["instance"], s["algorithm"], s["runs"],
                        f"{s['mean']:.2f}", f"{s['best']:.2f}", f"{s['worst']:.2f}",
                        f"{s['std']:.2f}", f"{s['time']:.2f}", s["feasible"]])

    # markdown: one table of mean penalties and one of feasible-run counts, ready to
    # paste into the dissertation
    instances = sorted({s["instance"] for s in summary})
    lut = {(s["instance"], s["algorithm"]): s for s in summary}

    lines = [f"# Results summary, {protocol} protocol", ""]

    lines += ["## Table 1: mean penalty (10 runs, lower is better, best on each instance in bold)", "",
              "| Instance | " + " | ".join(ALG_ORDER) + " |",
              "|---|" + "---|" * len(ALG_ORDER)]
    for inst in instances:
        vals = {a: lut[(inst, a)]["mean"] for a in ALG_ORDER if (inst, a) in lut}
        if not vals:
            continue
        best_val = min(vals.values())
        cells = []
        for a in ALG_ORDER:
            if a not in vals:
                cells.append("-")
            elif abs(vals[a] - best_val) < 1e-9:
                cells.append(f"**{vals[a]:.1f}**")
            else:
                cells.append(f"{vals[a]:.1f}")
        lines.append(f"| {inst} | " + " | ".join(cells) + " |")

    lines += ["", "## Table 2: feasible runs (of 10, how many satisfied every hard constraint)", "",
              "| Instance | " + " | ".join(ALG_ORDER) + " |",
              "|---|" + "---|" * len(ALG_ORDER)]
    for inst in instances:
        cells = [str(lut[(inst, a)]["feasible"]) if (inst, a) in lut else "-"
                 for a in ALG_ORDER]
        lines.append(f"| {inst} | " + " | ".join(cells) + " |")

    lines += ["", "## Table 3: full statistics (for the appendix)", "",
              "| Instance | Algorithm | Runs | Mean | Best | Worst | Std | Time (s) | Feasible |",
              "|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(
            f"| {s['instance']} | {s['algorithm']} | {s['runs']} | {s['mean']:.2f} | "
            f"{s['best']:.2f} | {s['worst']:.2f} | {s['std']:.2f} | "
            f"{s['time']:.1f} | {s['feasible']}/{s['runs']} |")

    with open(os.path.join(OUT_DIR, f"summary_{protocol}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


# 2. paired Wilcoxon tests

def paired_series(rows: list[dict], alg_a: str, alg_b: str,
                  instance: str = None) -> tuple[np.ndarray, np.ndarray]:
    """
        Extract the paired samples for two algorithms.

        The pairing key is (instance, run index), because the design gives every
        algorithm the same initial solution within a run index. Only pairs present
        on both sides are used.
        """
    idx = {}
    for r in rows:
        if instance and r["instance"] != instance:
            continue
        idx[(r["instance"], r["run"], r["algorithm"])] = float(r["penalty"])

    a_vals, b_vals = [], []
    keys = {(i, run) for (i, run, alg) in idx}
    for (i, run) in sorted(keys):
        if (i, run, alg_a) in idx and (i, run, alg_b) in idx:
            a_vals.append(idx[(i, run, alg_a)])
            b_vals.append(idx[(i, run, alg_b)])
    return np.array(a_vals), np.array(b_vals)


def run_wilcoxon(rows: list[dict], protocol: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    instances = sorted({r["instance"] for r in rows})

    lines = [f"# Paired Wilcoxon signed-rank tests, {protocol} protocol", "",
             "Null hypothesis: the two algorithms' penalty distributions do not differ.",
             "The significance level is 0.05; p < 0.05 means the difference is unlikely",
             "to be random variation.", "",
             "Pairing: the two results with the same (instance, run index) form a pair,",
             "because the design gives them the same initial solution.", ""]

    for alg_a, alg_b, question in KEY_COMPARISONS:
        lines += [f"## {alg_a} vs {alg_b}", "", f"**Question: {question}**", "",
                  "| Scope | Pairs | " + f"mean {alg_a} | mean {alg_b} | "
                  "p | Verdict |",
                  "|---|---|---|---|---|---|"]

        scopes = [("all instances pooled", None)] + [(i, i) for i in instances]
        for label, inst in scopes:
            a, b = paired_series(rows, alg_a, alg_b, inst)
            if len(a) < 3:
                continue
            if np.allclose(a, b):
                lines.append(f"| {label} | {len(a)} | {a.mean():.1f} | "
                             f"{b.mean():.1f} | - | identical results |")
                continue
            try:
                stat, p = wilcoxon(a, b)
            except ValueError as exc:
                lines.append(f"| {label} | {len(a)} | {a.mean():.1f} | "
                             f"{b.mean():.1f} | - | test not possible: {exc} |")
                continue
            if p < 0.05:
                winner = alg_a if a.mean() < b.mean() else alg_b
                verdict = f"**{winner} significantly better**"
            else:
                verdict = "no significant difference"
            lines.append(f"| {label} | {len(a)} | {a.mean():.1f} | "
                         f"{b.mean():.1f} | {p:.4g} | {verdict} |")
        lines.append("")

    with open(os.path.join(OUT_DIR, f"wilcoxon_{protocol}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


# 3. convergence plots

def plot_convergence(protocol: str) -> list[str]:
    """
        The x axis is cumulative evaluations, not iterations.

        IIA evaluates one solution per iteration and GA about 120 per generation, so
        an iteration axis would make the population algorithms appear to converge
        far faster than they do.
        """
    path = os.path.join(RESULTS_DIR, f"convergence_{protocol}.csv")
    if not os.path.isfile(path):
        print(f"no convergence data at {path}, skipping the plots")
        return []

    data = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            data[r["instance"]][r["algorithm"]].append(
                (int(r["evaluations"]), float(r["penalty"])))

    os.makedirs(OUT_DIR, exist_ok=True)
    colours = {"IIA": "#4C72B0", "SA": "#DD8452", "GA": "#55A868",
               "IGA": "#C44E52", "IGA-Fixed": "#8172B3"}
    written = []

    for inst, algs in sorted(data.items()):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for alg in ALG_ORDER:
            if alg not in algs:
                continue
            pts = sorted(algs[alg])
            x = [p[0] for p in pts]
            y = [p[1] for p in pts]
            ax.plot(x, y, label=alg, color=colours.get(alg), linewidth=1.4)

        ax.set_xlabel("Solution evaluations")
        ax.set_ylabel("Penalty of best solution found")
        ax.set_title(f"Convergence on {inst} ({protocol} protocol)")
        ax.set_yscale("log")          # penalties span several orders of magnitude, so a log axis is needed
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(frameon=False)
        fig.tight_layout()

        out = os.path.join(OUT_DIR, f"convergence_{protocol}_{inst}.png")
        fig.savefig(out, dpi=150)
        plt.close(fig)
        written.append(out)

    return written


# 4. budget sensitivity: how the ranking moves with the computational budget

#: the budget levels (solution evaluations) at which the ranking is taken
BUDGET_LEVELS = [10000, 20000, 50000, 100000, 150000, 200000,
                 250000, 300000, 350000, 400000, 450000, 500000]


def _curves(protocol: str) -> dict:
    """
        Read the convergence traces into {(instance, algorithm): [(evaluations, best
        penalty so far), ...]}, in ascending order of evaluations.

        [NEW] These traces were recorded during the main experiment, so this
        analysis reruns nothing.
        """
    path = os.path.join(RESULTS_DIR, f"convergence_{protocol}.csv")
    if not os.path.isfile(path):
        return {}
    data = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            data[(r["instance"], r["algorithm"])].append(
                (int(r["evaluations"]), float(r["penalty"])))
    for k in data:
        data[k].sort()
    return data


def _penalty_at(curve, budget: int):
    """
        What penalty would be reported if the run stopped at this budget.

        The trace records the solution that would be reported, so the last point at
        or below the budget is the answer. If the trace has no point before the
        budget, which happens while a population algorithm is still building its
        population, None is returned. That is not missing data: the algorithm has
        nothing to deliver at that budget.
        """
    best = None
    for ev, pen in curve:
        if ev <= budget:
            best = pen
        else:
            break
    return best


def budget_sensitivity(protocol: str) -> None:
    """
        How the ranking of the algorithms moves with the computational budget.

        At each budget level, read what each algorithm would report on each
        instance, rank within the instance (1 is best), then average the ranks
        across instances. Mean rank across data sets is how Demšar (2006) recommends
        comparing, and it is unaffected by the different penalty scales of the
        instances.

        One trap that has to be handled: a population algorithm spends over a
        hundred thousand evaluations building its initial population and has nothing
        to deliver before that. Letting each algorithm be ranked on whichever
        instances it happens to have data for would mean comparing means taken over
        different subsets of instances, which is not a comparison at all. So the
        ranking is taken only at budget levels where every algorithm has produced a
        solution on every instance, and the budget each algorithm first needs to
        reach that point is reported separately.

        The analysis uses only the convergence traces already recorded, so no new
        experiment is needed. Its limitation is that only run 1 of each (instance,
        algorithm) has a trace, so each cell is a single observation. Averaging over
        eight instances offsets some of the noise, but this is weaker evidence than
        the ten-run comparisons in the main table.
        """
    curves = _curves(protocol)
    if not curves:
        print(f"convergence_{protocol}.csv not found, skipping the budget sensitivity analysis")
        return

    instances = sorted({i for i, _ in curves})
    algs = [a for a in ALG_ORDER
            if a not in ABLATION_VARIANTS
            and any((i, a) in curves for i in instances)]

    # the budget at which each algorithm first has a solution on every instance
    first_full = {}
    for a in algs:
        starts = []
        for i in instances:
            c = curves.get((i, a))
            starts.append(c[0][0] if c else None)
        first_full[a] = None if any(s is None for s in starts) else max(starts)

    usable = [b for b in BUDGET_LEVELS
              if all(first_full[a] is not None and first_full[a] <= b for a in algs)]

    ranks = {a: [] for a in algs}
    for b in usable:
        for a in algs:
            rs = []
            for i in instances:
                vals = {x: _penalty_at(curves[(i, x)], b)
                        for x in algs if (i, x) in curves}
                if any(v is None for v in vals.values()):
                    continue
                # ties take the average rank, as in Demšar (2006).
                # This used to read 1 + (number better), which is the minimum rank for ties, and
                # with any tie the eleven ranks in a row summed to less than 1+2+...+11 = 66.
                better = sum(1 for v in vals.values() if v < vals[a])
                equal = sum(1 for v in vals.values() if v == vals[a])  # includes itself
                rs.append(better + (equal + 1) / 2)
            ranks[a].append(statistics.mean(rs) if rs else None)

    os.makedirs(OUT_DIR, exist_ok=True)

    with open(os.path.join(OUT_DIR, f"budget_sensitivity_{protocol}.csv"),
              "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["budget"] + algs)
        for j, b in enumerate(usable):
            w.writerow([b] + [f"{ranks[a][j]:.2f}" for a in algs])

    lines = [f"# Budget sensitivity, {protocol} protocol", "",
             "## When each algorithm first produces a solution on every instance", "",
             "| Algorithm | Evaluations before first solution |",
             "|---|---|"]
    for a in algs:
        v = first_full[a]
        lines.append(f"| {a} | {v:,} |" if v is not None else f"| {a} | - |")

    # [NEW] If an algorithm has no convergence data on some instances, for example
    #       because the experiment is not finished, there is no budget level at
    #       which every algorithm has a solution everywhere, and usable is empty.
    #       Print the first half and say so rather than crashing.
    if not usable:
        lines += ["",
                  "No budget level exists at which every algorithm has a solution on every",
                  "instance, so the ranking table is omitted. This occurs when convergence",
                  "data is incomplete for one or more algorithms."]
        path = os.path.join(OUT_DIR, f"budget_sensitivity_{protocol}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"budget sensitivity (incomplete data, first-solution budgets only) written to {path}")
        return

    lines += ["",
              "The population-based algorithms spend their first hundred thousand or more",
              "evaluations constructing an initial population, during which they have no",
              "solution to report at all. Ranking is therefore only meaningful from",
              f"{min(usable):,} evaluations onward, and that is where the table below starts.",
              "", "## Mean rank across the eight instances (1 = best)", "",
              "| Budget | " + " | ".join(algs) + " |",
              "|---|" + "---|" * len(algs)]
    for j, b in enumerate(usable):
        lines.append(f"| {b:,} | " + " | ".join(f"{ranks[a][j]:.2f}" for a in algs) + " |")

    # report only meaningful reversals: a gap above 0.25 that later reverses by more
    # than 0.25
    lines += ["", "## Rank reversals", "",
              "A reversal is reported only when the mean-rank gap between two algorithms",
              "exceeds 0.25 in one direction at one budget and exceeds 0.25 in the other",
              "direction at another, so that ties and noise are excluded.", ""]
    flips = []
    for x in range(len(algs)):
        for y in range(x + 1, len(algs)):
            a, bb = algs[x], algs[y]
            diffs = [ranks[a][j] - ranks[bb][j] for j in range(len(usable))]
            pos = [j for j, d in enumerate(diffs) if d > 0.25]
            neg = [j for j, d in enumerate(diffs) if d < -0.25]
            if pos and neg:
                jm, jp = min(neg + pos), max(neg + pos)
                flips.append((a, bb, usable[jm], ranks[a][jm], ranks[bb][jm],
                              usable[jp], ranks[a][jp], ranks[bb][jp]))
    if flips:
        lines.append("| A | B | Budget | rank A | rank B | Budget | rank A | rank B |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for a, bb, b1, r1a, r1b, b2, r2a, r2b in flips:
            lines.append(f"| {a} | {bb} | {b1:,} | {r1a:.2f} | {r1b:.2f} "
                         f"| {b2:,} | {r2a:.2f} | {r2b:.2f} |")
    else:
        lines.append("No reversal exceeding the threshold was observed over the "
                     "range of budgets examined.")

    with open(os.path.join(OUT_DIR, f"budget_sensitivity_{protocol}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    colours = {"IIA": "#4C72B0", "SA": "#DD8452", "GA": "#55A868",
               "IGA": "#C44E52", "IGA-Fixed": "#8172B3",
               "LNS": "#937860", "ALNS": "#DA8BC3",
               "LNS-tuned": "#8C8C8C", "ALNS-tuned": "#CCB974"}
    fig, ax = plt.subplots(figsize=(8, 5))
    for a in algs:
        ax.plot(usable, ranks[a], marker="o", ms=3.5, linewidth=1.5,
                label=a, color=colours.get(a))
    ax.set_xlabel("Solution evaluation budget")
    ax.set_ylabel("Mean rank across eight instances (1 = best)")
    ax.set_title(f"How the ranking depends on the budget ({protocol} protocol)")
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"budget_sensitivity_{protocol}.png"), dpi=150)
    plt.close(fig)
    print(f"budget sensitivity written to {OUT_DIR}/budget_sensitivity_{protocol}.md and .png")


def main() -> None:
    ap = argparse.ArgumentParser(description="analyse the OSA experimental results")
    ap.add_argument("--protocol", default="budget", choices=["budget", "native"])
    args = ap.parse_args()

    rows = load_rows(args.protocol)
    print(f"read {len(rows)} run records ({args.protocol} protocol)")

    summary = build_summary(rows)
    write_summary(summary, args.protocol)
    print(f"summary written to {OUT_DIR}/summary_{args.protocol}.md and .csv")

    run_wilcoxon(rows, args.protocol)
    print(f"tests written to {OUT_DIR}/wilcoxon_{args.protocol}.md")

    instance_level_stats(rows, args.protocol)

    budget_sensitivity(args.protocol)

    figs = plot_convergence(args.protocol)
    for f in figs:
        print(f"convergence plot {f}")


if __name__ == "__main__":
    main()
