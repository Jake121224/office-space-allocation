"""
Main script of the NOTSHARING insertion-increment diagnostic.

Usage:
    cd "final code"
    python3 diagnostics/run_diagnostic.py

Output:
    diagnostics/out/records_<instance>_<alg>_seed<k>.csv   every decision, raw
    diagnostics/out/summary.csv                            the summary
    diagnostics/out/equivalence.txt                        the equivalence assertions
"""
import sys, os, random, time, csv, json
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)

from osa.instance import Instance
from osa.constructive import GreedyBestOfSubset
from osa.termination import MaxEvaluations
from osa.lns import (LargeNeighbourhoodSearch, AdaptiveLargeNeighbourhoodSearch,
                     RandomRemoval, WorstRemoval, RoomRemoval, ConstraintRemoval,
                     GreedyRepair, RegretRepair)
from osa import budget
import diag_repair as D

BUDGET = 500_000
CAND = 15
SEEDS = [1, 2, 3]
INSTANCES = {
    "nott":      f"{ROOT}/data/nott.txt",
    "s000_v000": f"{ROOT}/data/s000_v000.txt",
}
# three sampling windows, early, middle and late, defined on the cumulative
# evaluation count
WINDOWS = [(0, 15_000), (245_000, 260_000), (485_000, 500_000)]
PHASES = ["early", "mid", "late"]

# exactly the LNS and ALNS parameters used in run_experiments.py
LNS_KW = dict(min_destroy_rate=0.006, max_destroy_rate=0.03,
              initial_temp=50.0, cooling_rate=0.995)


def build(alg, diagnostic):
    destroy = [RandomRemoval(), WorstRemoval(), RoomRemoval(), ConstraintRemoval()]
    if diagnostic:
        repair = [D.DiagGreedyRepair(CAND), D.DiagRegretRepair(CAND)]
    else:
        repair = [GreedyRepair(CAND), RegretRepair(CAND)]
    cls = LargeNeighbourhoodSearch if alg == "LNS" else AdaptiveLargeNeighbourhoodSearch
    return cls(destroy_operators=destroy, repair_operators=repair, **LNS_KW)


def run(inst, alg, seed, diagnostic):
    budget.reset_evaluations()
    if diagnostic:
        D.reset(WINDOWS, PHASES)
        D.ENABLED = True
    else:
        D.ENABLED = False
    # seeded as in run_experiments.py: the initial solution and the search
    # separately
    import numpy as np
    random.seed(seed); np.random.seed(seed)
    init = GreedyBestOfSubset(subset_size=CAND).construct(inst)
    alg_index = {"LNS": 5, "ALNS": 6}[alg]
    random.seed(seed * 100 + alg_index); np.random.seed(seed * 100 + alg_index)
    algo = build(alg, diagnostic)
    t0 = time.perf_counter()
    res = algo.solve(init, MaxEvaluations(BUDGET))
    wall = time.perf_counter() - t0
    return res, wall


def main():
    out = os.path.join(HERE, "out")
    os.makedirs(out, exist_ok=True)
    eq_lines = []
    summary = []

    for iname, path in INSTANCES.items():
        inst = Instance.from_file(path)
        for alg in ["LNS", "ALNS"]:
            for seed in SEEDS:
                # equivalence: the original and the instrumented operator must give the same
                # result under the same seed
                r_plain, t_plain = run(inst, alg, seed, diagnostic=False)
                ev_plain = budget.evaluations()
                r_diag, t_diag = run(inst, alg, seed, diagnostic=True)
                ev_diag = budget.evaluations()
                same_alloc = (list(r_plain.best_solution.allocation)
                              == list(r_diag.best_solution.allocation))
                same_pen = abs(r_plain.best_fitness.total
                               - r_diag.best_fitness.total) < 1e-9
                same_ev = ev_plain == ev_diag
                eq_lines.append(
                    f"{iname:10s} {alg:5s} seed={seed}  same solution={same_alloc}  "
                    f"same penalty={same_pen} ({r_plain.best_fitness.total:.2f})  "
                    f"same evaluations={same_ev} ({ev_plain})  "
                    f"search time original {t_plain:.1f}s instrumented {t_diag:.1f}s "
                    f"of which true-value overhead {D.OVERHEAD_S:.1f}s")
                assert same_alloc and same_pen and same_ev, \
                    f"the instrumented version changed the search: {iname} {alg} seed={seed}"

                # store the raw records
                fn = os.path.join(out, f"records_{iname}_{alg}_seed{seed}.csv")
                with open(fn, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(D.RECORDS[0].keys()))
                    w.writeheader(); w.writerows(D.RECORDS)

                # summarise
                for ph in PHASES:
                    for op in ["greedy", "regret"]:
                        rs = [r for r in D.RECORDS
                              if r["phase"] == ph and r["op"] == op]
                        if not rs:
                            continue
                        nc = sum(r["n_candidates"] for r in rs)
                        nw = sum(r["n_wrong_cost"] for r in rs)
                        summary.append({
                            "instance": iname, "algorithm": alg, "seed": seed,
                            "phase": ph, "operator": op,
                            "decisions": len(rs),
                            "candidates": nc,
                            "candidates_with_error": nw,
                            "pct_candidates_with_error": 100.0 * nw / nc if nc else 0.0,
                            "missed_penalty_mean_per_wrong_candidate":
                                (sum(r["missed_total"] for r in rs) / nw) if nw else 0.0,
                            "missed_penalty_max": max(r["missed_max"] for r in rs),
                            "suboptimal_decisions": sum(1 for r in rs if r["suboptimal"]),
                            "pct_suboptimal": 100.0 * sum(1 for r in rs if r["suboptimal"]) / len(rs),
                            "mean_regret_when_suboptimal":
                                (sum(r["regret"] for r in rs if r["suboptimal"]) /
                                 max(1, sum(1 for r in rs if r["suboptimal"]))),
                        })
                print(f"done {iname} {alg} seed={seed}, {len(D.RECORDS)} decisions recorded")

    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)
    with open(os.path.join(out, "equivalence.txt"), "w") as f:
        f.write("Original operator against the instrumented one: equivalence under the same seed\n")
        f.write("(every line must read True, or the diagnostic data cannot be trusted)\n\n")
        f.write("\n".join(eq_lines) + "\n")
    print("\nequivalence check:")
    print("\n".join(eq_lines))


if __name__ == "__main__":
    main()
