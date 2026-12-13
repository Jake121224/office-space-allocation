"""
Paired before-and-after comparison of the NOTSHARING fix.

The rules:
  - the parameters, the budget and the seeding match run_experiments.py exactly;
  - before and after are paired within a seed and compared seed by seed;
  - before uses osa/ (the version every reported result came from), after uses
    osa_notsharing_fixed/;
  - the conclusion applies to the instances and configurations tested and is not
    extrapolated.

Usage:
    cd "final code"
    python3 diagnostics/fix_comparison.py
Output:
    diagnostics/out/fix_comparison_raw.csv
    diagnostics/out/fix_comparison_summary.csv
"""
import sys, os, time, csv, random, types, statistics
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from osa.instance import Instance
from osa.constructive import GreedyBestOfSubset
from osa.termination import MaxEvaluations
from osa import budget

# The fixed and the original version must share one budget, fitness and instance
# module, or the stopping condition cannot see the count. So the fixed package is
# not imported wholesale: only the corrected _insertion_cost is swapped into
# osa.lns at run time and swapped back afterwards. The difference between the two
# versions is therefore exactly that one function.
import osa.lns as L

_SRC = open(os.path.join(ROOT, "osa_notsharing_fixed", "lns.py"), encoding="utf8").read()
_ns = dict(L.__dict__)                      # reuse every module-level name from osa.lns
_start = _SRC.index("def _insertion_cost(")
_end = _SRC.index("class ", _start)
exec(compile(_SRC[_start:_end], "osa_notsharing_fixed/lns.py", "exec"), _ns)
FIXED_INSERTION_COST = _ns["_insertion_cost"]
ORIG_INSERTION_COST = L._insertion_cost
assert FIXED_INSERTION_COST is not ORIG_INSERTION_COST

BUDGET = 500_000
SUBSET = 15
SEEDS = list(range(1, 11))
ALG_INDEX = {"LNS": 5, "ALNS": 6, "LNS-tuned": 7, "ALNS-tuned": 8}
INSTANCES = {"nott": f"{ROOT}/data/nott.txt",
             "s000_v000": f"{ROOT}/data/s000_v000.txt"}
# as in run_experiments.py
MIN_D, MAX_D, COOL = 0.006, 0.03, 0.995
TEMP = {"LNS": 50.0, "ALNS": 50.0, "LNS-tuned": 500.0, "ALNS-tuned": 500.0}


def build(alg):
    destroy = [L.RandomRemoval(), L.WorstRemoval(),
               L.RoomRemoval(), L.ConstraintRemoval()]
    repair = [L.GreedyRepair(SUBSET), L.RegretRepair(SUBSET)]
    cls = (L.LargeNeighbourhoodSearch if alg.startswith("LNS")
           else L.AdaptiveLargeNeighbourhoodSearch)
    return cls(destroy_operators=destroy, repair_operators=repair,
               min_destroy_rate=MIN_D, max_destroy_rate=MAX_D,
               initial_temp=TEMP[alg], cooling_rate=COOL)


def one_run(version, inst, alg, seed):
    L._insertion_cost = (FIXED_INSERTION_COST if version == "after"
                         else ORIG_INSERTION_COST)
    budget.reset_evaluations()
    random.seed(seed); np.random.seed(seed)
    init = GreedyBestOfSubset(subset_size=SUBSET).construct(inst)
    ai = ALG_INDEX[alg]
    random.seed(seed * 100 + ai); np.random.seed(seed * 100 + ai)
    algo = build(alg)
    t0 = time.perf_counter()
    r = algo.solve(init, MaxEvaluations(BUDGET))
    el = time.perf_counter() - t0
    f = r.best_fitness
    return dict(penalty=f.total, feasible=int(f.hard_violation == 0.0),
                time_s=el, evaluations=budget.evaluations())


def main():
    out = os.path.join(HERE, "out"); os.makedirs(out, exist_ok=True)
    raw = []
    for iname, path in INSTANCES.items():
        inst = Instance.from_file(path)
        for alg in ALG_INDEX:
            for seed in SEEDS:
                for tag in ("before", "after"):
                    r = one_run(tag, inst, alg, seed)
                    r.update(instance=iname, algorithm=alg, seed=seed, version=tag)
                    raw.append(r)
                print(f"{iname:10s} {alg:11s} seed={seed:2d}  "
                      f"before {raw[-2]['penalty']:9.2f} (feasible {raw[-2]['feasible']})  "
                      f"after {raw[-1]['penalty']:9.2f} (feasible {raw[-1]['feasible']})", flush=True)
    with open(os.path.join(out, "fix_comparison_raw.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0].keys())); w.writeheader(); w.writerows(raw)

    summ = []
    for iname in INSTANCES:
        for alg in ALG_INDEX:
            b = [r for r in raw if r["instance"] == iname and r["algorithm"] == alg and r["version"] == "before"]
            a = [r for r in raw if r["instance"] == iname and r["algorithm"] == alg and r["version"] == "after"]
            b.sort(key=lambda r: r["seed"]); a.sort(key=lambda r: r["seed"])
            diffs = [x["penalty"] - y["penalty"] for y, x in zip(b, a)]  # after - before
            summ.append(dict(
                instance=iname, algorithm=alg, seeds=len(b),
                mean_before=statistics.mean(r["penalty"] for r in b),
                mean_after=statistics.mean(r["penalty"] for r in a),
                feasible_before=sum(r["feasible"] for r in b),
                feasible_after=sum(r["feasible"] for r in a),
                time_before=statistics.mean(r["time_s"] for r in b),
                time_after=statistics.mean(r["time_s"] for r in a),
                seeds_improved=sum(1 for d in diffs if d < -1e-9),
                seeds_worse=sum(1 for d in diffs if d > 1e-9),
                seeds_tied=sum(1 for d in diffs if abs(d) <= 1e-9),
                mean_paired_diff=statistics.mean(diffs)))
    with open(os.path.join(out, "fix_comparison_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys())); w.writeheader(); w.writerows(summ)
    print("\ndone")


if __name__ == "__main__":
    main()
