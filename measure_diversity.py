#!/usr/bin/env python3
"""
measure_diversity.py: measuring population diversity directly.

[NEW] This script is new.

Why
---
Section 7.4.2 offers the explanation that Zhang's defective normalisation
happens to keep the population diverse, and that correcting it makes the
population collapse and the search stop exploring. Until now that was an
inference from the aggregate results and a single trace; diversity itself was
never measured. This script measures it.

The measure
-----------
Population diversity is the mean normalised Hamming distance over all pairs of
individuals:

    D = mean over all pairs (i, j) of (entities in different rooms) / n

D = 0 means every individual is identical; larger D means the allocations differ
more.

How
---
A subclass overrides the selection method each algorithm calls once per
generation, and records diversity before delegating to the parent. That way the
library is not modified, no random numbers are consumed so the search trajectory
is unchanged, and Solution.fitness() is never called so no budget is spent.

SAMPLE_EVERY sets the sampling interval. Computing 1,225 pairs across 158
entities every generation is too slow, and sampling periodically shows the trend
just as well.
"""
import argparse, csv, os, random, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from osa.instance import Instance
from osa.constructive import GreedyBestOfSubset
from osa.termination import MaxEvaluations
from osa.evolutionary import (GeneticAlgorithm, ImprovedGeneticAlgorithm,
                              ImprovedGeneticAlgorithmFixed,
                              IGANormalisationOnly, IGAAdaptivePenaltyOnly)
from osa import budget

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "experiment_results", "analysis")
SAMPLE_EVERY = 20          # generations between diversity samples
BUDGET = 500000
POP = 50
SUBSET = 15


def diversity(population) -> float:
    """Mean normalised Hamming distance over all pairs. Consumes no random numbers and no budget."""
    m = np.array([list(s.allocation) for s in population])
    k, n = m.shape
    if k < 2:
        return 0.0
    total = 0
    for i in range(k - 1):
        total += int(np.count_nonzero(m[i] != m[i + 1:]))
    return total / (k * (k - 1) / 2) / n


class _Recorder:
    """Records the (evaluations, diversity) series."""
    def __init__(self):
        self.evals, self.values, self._gen = [], [], 0

    def maybe(self, population):
        if self._gen % SAMPLE_EVERY == 0:
            self.evals.append(budget.evaluations())
            self.values.append(diversity(population))
        self._gen += 1


def make(cls, base_select):
    """Build a diversity-recording subclass of an algorithm. base_select names the selection method it calls each generation."""
    class Traced(cls):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.recorder = _Recorder()
        def _hook(self, population):
            self.recorder.maybe(population)
    def wrapper(self, population, *a, **kw):
        self._hook(population)
        return getattr(cls, base_select)(self, population, *a, **kw)
    setattr(Traced, base_select, wrapper)
    Traced.__name__ = "Traced" + cls.__name__
    return Traced


VARIANTS = [
    ("GA",           make(GeneticAlgorithm, "_select_roulette")),
    ("IGA",          make(ImprovedGeneticAlgorithm, "_select_ranked")),
    ("IGA-NormOnly", make(IGANormalisationOnly, "_select_ranked")),
    ("IGA-PenOnly",  make(IGAAdaptivePenaltyOnly, "_select_ranked")),
    ("IGA-Fixed",    make(ImprovedGeneticAlgorithmFixed, "_select_ranked")),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="measure population diversity in the genetic algorithm family")
    ap.add_argument("--instances", default="nott,s000_v000")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--budget", type=int, default=BUDGET)
    args = ap.parse_args()

    csv_dirs = [os.path.join(BASE_DIR, "data")]
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "diversity.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "algorithm", "run", "evaluations", "diversity"])
        for iname in args.instances.split(","):
            src = next(os.path.join(d, iname + ".txt") for d in csv_dirs
                       if os.path.exists(os.path.join(d, iname + ".txt")))
            inst = Instance.from_file(src)
            for aname, cls in VARIANTS:
                for run in range(1, args.runs + 1):
                    budget.reset_evaluations()
                    random.seed(run); np.random.seed(run)
                    init = GreedyBestOfSubset(SUBSET).construct(inst)
                    random.seed(run * 100); np.random.seed(run * 100)
                    alg = cls(population_size=POP,
                              constructive=GreedyBestOfSubset(SUBSET))
                    t0 = time.time()
                    res = alg.solve(init, MaxEvaluations(args.budget))
                    for e, d in zip(alg.recorder.evals, alg.recorder.values):
                        w.writerow([iname, aname, run, e, f"{d:.6f}"])
                    f.flush()
                    print(f"  [{iname}] {aname:<14} run {run}: "
                          f"penalty {res.best_fitness.total:8.1f}, "
                          f"diversity {alg.recorder.values[0]:.4f} -> "
                          f"{alg.recorder.values[-1]:.4f}, "
                          f"{time.time()-t0:.0f}s", flush=True)
    print(f"\ndiversity data written to {path}")


if __name__ == "__main__":
    main()
