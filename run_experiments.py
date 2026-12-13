#!/usr/bin/env python3
"""
run_experiments.py: the experiment runner.

What it does. It runs every metaheuristic on all eight instances, several times
each, writes every run to a CSV, aggregates the results into a table and saves
the convergence data.

The two budget protocols
------------------------
One iteration costs very different amounts in different algorithms: IIA and SA
evaluate one solution per iteration, GA and IGA several hundred per generation.
So "IIA for 20,000 iterations" and "IGA for 3,000 generations" are not the same
size of run at all (roughly 20,000 evaluations against roughly 600,000), and
putting the two sets of numbers in one table and comparing them does not hold.

The script therefore supports two protocols, answering two different questions:

  budget (the main table, the default)
      every algorithm is given the same number of solution evaluations (500,000
      by default), and whichever finds the better solution inside that budget is
      the better algorithm. This is the usual practice in empirical work on
      metaheuristics, it is independent of machine speed and language, and it
      can be reproduced. This table answers which algorithm is better.

  native (the secondary table)
      each algorithm runs at the setting its own author used: 20,000 iterations
      for IIA and SA, 3,000 generations for GA and IGA. This table cannot be
      used to compare algorithms, because the budgets are not equal. Its purpose
      is to line this project's numbers up against those in Saxena's and Zhang's
      dissertations, as evidence that the reimplementation is correct.

Running it, from the final code directory
-----------------------------------------

  cd "final code"

  A quick check (the small game instance only, one run each, under a minute):
      python3 run_experiments.py --quick

  The full experiment (8 instances x 5 algorithms x 10 runs, both protocols):
      python3 run_experiments.py

  One protocol only:
      python3 run_experiments.py --protocol budget
      python3 run_experiments.py --protocol native

  Other options:
      python3 run_experiments.py --runs 3
      python3 run_experiments.py --instance nott
      python3 run_experiments.py --budget 200000

Runs can be resumed. Each run is written to the CSV and flushed as soon as it
finishes, so if the script is stopped and started again, the (instance,
algorithm, run) triples already done are skipped and it carries on where it left
off.

This script uses the osa framework; it does not modify anything in it.
"""

import argparse
import csv
import os
import random
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

import numpy as np

from osa import budget as budget_counter
from osa.instance import Instance
from osa.constructive import GreedyBestOfSubset
from osa.neighbourhood import Relocate, Swap
from osa.termination import MaxIterations, MaxEvaluations
from osa.metaheuristics import IterativeImprovement, SimulatedAnnealing
from osa.evolutionary import (GeneticAlgorithm, ImprovedGeneticAlgorithm,
                              ImprovedGeneticAlgorithmFixed,
                              IGANormalisationOnly, IGAAdaptivePenaltyOnly)
from osa.swarm import ArtificialBeeColony, HarmonySearch
from osa.lns import (LargeNeighbourhoodSearch, AdaptiveLargeNeighbourhoodSearch,
                     RandomRemoval, WorstRemoval, RoomRemoval, ConstraintRemoval,
                     GreedyRepair, RegretRepair)


# settings: the scale of the experiment is changed here and nowhere else

CSV_DIRS = [
    os.path.join(BASE_DIR, "data"),
]

N_RUNS = 10                 # runs per algorithm per instance; the algorithms are stochastic, so an average
                            # over several runs is needed
SUBSET_SIZE = 15            # subset size for GreedyBestOfSubset
EVALUATION_BUDGET = 500000  # budget protocol: the shared evaluation budget
IIA_SA_ITERATIONS = 20000   # native protocol: Saxena's iteration count
GA_IGA_GENERATIONS = 3000   # native protocol: Zhang's generation count
POP_SIZE = 50               # population size for GA and IGA (Zhang uses 50)

OUTPUT_DIR = os.path.join(BASE_DIR, "experiment_results")

QUICK_INSTANCE = "game"
QUICK_N_RUNS = 1

# the fixed order of the algorithms, which also generates the random seeds and
# so keeps runs reproducible.
# Append to the end only, never insert in the middle: the seed comes from
# ALG_ORDER.index(), so an insertion changes the seed of every algorithm after
# it and the 1,120 runs already completed could not be reproduced.
ALG_ORDER = ["IIA", "SA", "GA", "IGA", "IGA-Fixed", "LNS", "ALNS",
             "LNS-tuned", "ALNS-tuned",
             "IGA-NormOnly", "IGA-PenOnly",
             "ABC", "HS"]

# algorithms that run under the budget protocol only.
# LNS and ALNS are new to this project and appear in neither source
# dissertation, so there is no original setting to reproduce and the native
# table means nothing for them.
BUDGET_ONLY_ALGORITHMS = {"LNS", "ALNS", "LNS-tuned", "ALNS-tuned",
                          "IGA-NormOnly", "IGA-PenOnly",
                          "ABC", "HS"}

# LNS and ALNS parameters, from the parameter exploration of Section 6.6:
# ten configurations over two rounds on nott at a 200,000 evaluation budget. The
# conclusion was that a smaller destroy fraction is better, and the best
# configuration destroyed 0.6 to 3 per cent at an initial temperature of 50.
LNS_MIN_DESTROY = 0.006
LNS_MAX_DESTROY = 0.03
LNS_INITIAL_TEMP = 50.0
LNS_COOLING = 0.995
LNS_CANDIDATE_ROOMS = 15

# initial temperature for LNS-tuned and ALNS-tuned.
# The first round varied destroy fraction and temperature together, so the two
# could not be separated. A follow-up 3x2 factorial design (three destroy
# fractions x two temperatures, three instances x five seeds) showed that
# temperature dominates (T=500 is 29 per cent better than T=50) and that the
# trend in destroy fraction holds independently, smaller being better and
# monotone at both temperatures. The best combination is 0.6-3 per cent with
# T=500, whereas the 0.6-3 per cent with T=50 chosen in the first round came
# fourth of the six. These two algorithms are rerun at the corrected temperature
# and reported alongside LNS and ALNS, so that the effect of tuning can be read
# straight off the table.
LNS_TUNED_INITIAL_TEMP = 500.0

# the convergence trace is saved for run 1 of each (instance, algorithm) only,
# or the files become unmanageable
CONVERGENCE_RUN = 1


# step one: collect the instances

def collect_instances() -> list[tuple[str, str]]:
    """Collect the .txt instances from CSV_DIRS, keeping one copy of any that appear in both."""
    found: dict[str, str] = {}
    for folder in CSV_DIRS:
        if not os.path.isdir(folder):
            print(f"warning: folder {folder} not found, skipping")
            continue
        for fname in sorted(os.listdir(folder)):
            if fname.endswith(".txt"):
                name = fname[:-4]
                if name not in found:
                    found[name] = os.path.join(folder, fname)
    return [(name, found[name]) for name in sorted(found)]


# step two: build the algorithms

def build_algorithm(alg_name: str, protocol: str):
    """
        Build an algorithm object by name.

        IIA and SA use the random forms of Relocate and Swap, matching Saxena's
        Rnd_Rnd. GA, IGA and IGA-Fixed all take their initial population from
        GreedyBestOfSubset, so the three start from the same conditions and any
        difference comes from the algorithm itself.
        """
    operators = [Relocate("random"), Swap("random")]
    init_constructor = GreedyBestOfSubset(subset_size=SUBSET_SIZE)

    if alg_name == "IIA":
        return IterativeImprovement(operators=operators)

    if alg_name == "SA":
        # SA's cooling rate depends on an expected iteration count, which the budget
        # protocol does not fix in advance. It is estimated from the budget: on these
        # instances an iteration costs about one evaluation, so the budget is used as
        # the iteration count.
        expected_iters = (EVALUATION_BUDGET if protocol == "budget"
                          else IIA_SA_ITERATIONS)
        return SimulatedAnnealing(
            operators=operators,
            initial_temp=500.0,
            max_iterations=expected_iters,
        )

    if alg_name == "GA":
        return GeneticAlgorithm(population_size=POP_SIZE,
                                constructive=init_constructor)
    if alg_name == "IGA":
        return ImprovedGeneticAlgorithm(population_size=POP_SIZE,
                                        constructive=init_constructor)
    if alg_name == "IGA-Fixed":
        return ImprovedGeneticAlgorithmFixed(population_size=POP_SIZE,
                                             constructive=init_constructor)

    # ablation variants, each changing one of IGA-Fixed's two changes; see
    # evolutionary.py
    if alg_name == "IGA-NormOnly":
        return IGANormalisationOnly(population_size=POP_SIZE,
                                    constructive=init_constructor)
    if alg_name == "IGA-PenOnly":
        return IGAAdaptivePenaltyOnly(population_size=POP_SIZE,
                                      constructive=init_constructor)

    # [NEW] the two nature-inspired population algorithms, the second item in
    #       Saxena's (2023) future work. Population size and initial construction
    #       match GA and IGA, so the comparison holds.
    if alg_name == "ABC":
        return ArtificialBeeColony(colony_size=POP_SIZE,
                                   constructive=init_constructor)
    if alg_name == "HS":
        return HarmonySearch(memory_size=POP_SIZE,
                             constructive=init_constructor)

    if alg_name in ("LNS", "ALNS", "LNS-tuned", "ALNS-tuned"):
        # four destroy operators and two repair operators. The two versions share the
        # same operator pool and differ only in how an operator is chosen: LNS draws
        # uniformly, ALNS by the weights it has learned.
        destroy = [RandomRemoval(), WorstRemoval(),
                   RoomRemoval(), ConstraintRemoval()]
        repair = [GreedyRepair(LNS_CANDIDATE_ROOMS),
                  RegretRepair(LNS_CANDIDATE_ROOMS)]
        cls = (LargeNeighbourhoodSearch
               if alg_name in ("LNS", "LNS-tuned")
               else AdaptiveLargeNeighbourhoodSearch)
        temp = (LNS_TUNED_INITIAL_TEMP if alg_name.endswith("-tuned")
                else LNS_INITIAL_TEMP)
        return cls(destroy_operators=destroy, repair_operators=repair,
                   min_destroy_rate=LNS_MIN_DESTROY,
                   max_destroy_rate=LNS_MAX_DESTROY,
                   initial_temp=temp,
                   cooling_rate=LNS_COOLING)

    raise ValueError(f"unknown algorithm: {alg_name}")


def build_termination(alg_name: str, protocol: str):
    """The stopping condition for this protocol."""
    if protocol == "budget":
        return MaxEvaluations(EVALUATION_BUDGET)
    if alg_name in ("IIA", "SA"):
        return MaxIterations(IIA_SA_ITERATIONS)
    return MaxIterations(GA_IGA_GENERATIONS)


# step three: one run

def run_one(instance: Instance, alg_name: str, protocol: str, run_index: int) -> dict:
    """
        Run one algorithm once on one instance and return the record.

        How the seeds work:
          - the initial solution is seeded from run_index alone, so within one run
            every algorithm starts from the same initial solution. That pairs the
            comparison and removes some of the random variation.
          - the algorithm's own randomness is seeded from (run_index, algorithm
            index), so the algorithms do not interfere with each other.
          Both are fixed, so the whole experiment reruns identically.
        """
    alg_index = ALG_ORDER.index(alg_name)

    # zero the evaluation counter. Note that building the initial solution counts
    # against the budget too, or GA and IGA, which build fifty individuals of their
    # own, would be treated unfairly.
    budget_counter.reset_evaluations()

    random.seed(run_index)
    np.random.seed(run_index)
    init = GreedyBestOfSubset(subset_size=SUBSET_SIZE).construct(instance)
    init_penalty = init.fitness().total

    random.seed(run_index * 100 + alg_index)
    np.random.seed(run_index * 100 + alg_index)

    algorithm = build_algorithm(alg_name, protocol)
    termination = build_termination(alg_name, protocol)

    t0 = time.perf_counter()
    result = algorithm.solve(init, termination)
    elapsed = time.perf_counter() - t0

    f = result.best_fitness
    return {
        "instance": instance.name,
        "algorithm": alg_name,
        "run": run_index,
        "penalty": f.total,
        "space_misuse": f.space_misuse,
        "soft_violation": f.soft_violation,
        "hard_violation": f.hard_violation,
        "feasible": f.hard_violation == 0.0,
        "initial_penalty": init_penalty,
        "iterations": result.iterations_run,
        "evaluations": result.evaluations_used,
        "time": elapsed,
        "_convergence": result.convergence,
        "_convergence_evals": result.convergence_evals,
    }


# step four: writing the files

RAW_FIELDS = ["instance", "algorithm", "run", "penalty", "space_misuse",
              "soft_violation", "hard_violation", "feasible", "initial_penalty",
              "iterations", "evaluations", "time"]


def raw_path(protocol: str) -> str:
    """The detail file has a fixed name, without a timestamp, so an interrupted run can append to it."""
    return os.path.join(OUTPUT_DIR, f"raw_results_{protocol}.csv")


def load_done(protocol: str) -> set:
    """Read back the (instance, algorithm, run) triples already done, so they can be skipped."""
    path = raw_path(protocol)
    done = set()
    if not os.path.isfile(path):
        return done
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            done.add((row["instance"], row["algorithm"], int(row["run"])))
    return done


def _retry(fn, what: str, attempts: int = 6):
    """
        Retry wrapper.

        [NEW] macOS access control on the Documents directory occasionally refuses a
        write for a moment (PermissionError: Operation not permitted). The refusal
        is transient, but letting it propagate would throw away an experiment that
        has been running for a dozen hours. This backs off and retries a few times,
        and if every attempt fails it skips that one record rather than stopping the
        experiment.
        """
    delay = 1.0
    for i in range(attempts):
        try:
            return fn()
        except (PermissionError, OSError) as exc:
            if i == attempts - 1:
                print(f"  warning: {what} failed {attempts} times in a row, skipping this record. Reason: {exc}",
                      flush=True)
                return None
            time.sleep(delay)
            delay *= 2


def append_raw(protocol: str, row: dict) -> None:
    """Append one run to the detail file and flush it immediately."""
    _retry(lambda: _append_raw_once(protocol, row), "detail write")


def _append_raw_once(protocol: str, row: dict) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = raw_path(protocol)
    is_new = not os.path.isfile(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(RAW_FIELDS)
        w.writerow([
            row["instance"], row["algorithm"], row["run"],
            f"{row['penalty']:.2f}", f"{row['space_misuse']:.2f}",
            f"{row['soft_violation']:.2f}", f"{row['hard_violation']:.2f}",
            int(row["feasible"]), f"{row['initial_penalty']:.2f}",
            row["iterations"], row["evaluations"], f"{row['time']:.2f}",
        ])
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass  # [NEW] flush has already reached the system buffer, so a failing fsync does not
                  # threaten the data


def append_convergence(protocol: str, row: dict) -> None:
    """Save the convergence trace: cumulative evaluations against the penalty of the best solution at that point."""
    _retry(lambda: _append_convergence_once(protocol, row), "convergence write")


def _append_convergence_once(protocol: str, row: dict) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"convergence_{protocol}.csv")
    is_new = not os.path.isfile(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(["instance", "algorithm", "run", "evaluations", "penalty"])
        for ev, pen in zip(row["_convergence_evals"], row["_convergence"]):
            w.writerow([row["instance"], row["algorithm"], row["run"],
                        ev, f"{pen:.2f}"])
        f.flush()


def make_summary(protocol: str) -> list[dict]:
    """Read every result back from the detail file and aggregate by (instance, algorithm)."""
    path = raw_path(protocol)
    if not os.path.isfile(path):
        return []
    groups: dict[tuple[str, str], list[dict]] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            groups.setdefault((r["instance"], r["algorithm"]), []).append(r)

    summary = []
    for (inst, alg), rs in groups.items():
        pens = [float(r["penalty"]) for r in rs]
        times = [float(r["time"]) for r in rs]
        evals = [int(r["evaluations"]) for r in rs]
        summary.append({
            "instance": inst,
            "algorithm": alg,
            "runs": len(rs),
            "mean_penalty": sum(pens) / len(pens),
            "best_penalty": min(pens),
            "worst_penalty": max(pens),
            "std_penalty": float(np.std(pens, ddof=1)) if len(pens) > 1 else 0.0,
            "mean_time": sum(times) / len(times),
            "mean_evaluations": sum(evals) / len(evals),
            "feasible_runs": sum(1 for r in rs if int(r["feasible"]) == 1),
        })
    summary.sort(key=lambda s: (s["instance"], ALG_ORDER.index(s["algorithm"])
                                if s["algorithm"] in ALG_ORDER else 99))
    return summary


def save_summary(protocol: str, summary: list[dict], timestamp: str) -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"summary_{protocol}_{timestamp}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "algorithm", "runs", "mean_penalty", "best_penalty",
                    "worst_penalty", "std_penalty", "mean_time_s",
                    "mean_evaluations", "feasible_runs"])
        for s in summary:
            w.writerow([s["instance"], s["algorithm"], s["runs"],
                        f"{s['mean_penalty']:.2f}", f"{s['best_penalty']:.2f}",
                        f"{s['worst_penalty']:.2f}", f"{s['std_penalty']:.2f}",
                        f"{s['mean_time']:.2f}", f"{s['mean_evaluations']:.0f}",
                        s["feasible_runs"]])
    return path


def print_summary(protocol: str, summary: list[dict]) -> None:
    title = ("common evaluation budget (main table: for comparing algorithms)"
             if protocol == "budget"
             else "original settings (secondary table: for checking against the "
                  "published numbers, not for comparing algorithms)")
    print()
    print("=" * 92)
    print(f"results [{protocol}] {title}   lower penalty is better")
    print("=" * 92)

    header = (f"{'algorithm':<11}{'mean':>12}{'best':>12}{'worst':>12}"
              f"{'sd':>11}{'mean time (s)':>15}{'feasible':>12}")
    current = None
    for s in summary:
        if s["instance"] != current:
            current = s["instance"]
            print(f"\ninstance {current}")
            print(header)
            print("-" * 92)
        print(f"{s['algorithm']:<11}{s['mean_penalty']:>12.2f}{s['best_penalty']:>12.2f}"
              f"{s['worst_penalty']:>12.2f}{s['std_penalty']:>11.2f}"
              f"{s['mean_time']:>13.2f}{s['feasible_runs']:>8}/{s['runs']}")

    print()
    print("lowest mean penalty on each instance:")
    best: dict[str, tuple[str, float]] = {}
    for s in summary:
        cur = best.get(s["instance"])
        if cur is None or s["mean_penalty"] < cur[1]:
            best[s["instance"]] = (s["algorithm"], s["mean_penalty"])
    for inst in sorted(best):
        alg, pen = best[inst]
        print(f"  {inst:<12} -> {alg:<10} (mean {pen:.2f})")
    print()


# main

def main() -> None:
    """Parse the arguments, then run instance by instance and algorithm by algorithm, writing as it goes."""
    parser = argparse.ArgumentParser(
        description="OSA experiments: 8 instances x the metaheuristics")
    parser.add_argument("--quick", action="store_true",
                        help="quick check: the small game instance only, one run per algorithm")
    parser.add_argument("--runs", type=int, default=None,
                        help="runs per algorithm (default 10)")
    parser.add_argument("--instance", type=str, default=None,
                        help="run one named instance only, for example nott")
    parser.add_argument("--protocol", type=str, default="both",
                        choices=["budget", "native", "both"],
                        help="protocol: budget (main), native (secondary), or both")
    parser.add_argument("--budget", type=int, default=None,
                        help=f"evaluation budget for the budget protocol (default {EVALUATION_BUDGET})")
    parser.add_argument("--algorithms", type=str, default=None,
                        help="run only these algorithms, comma separated, for example LNS,ALNS")
    args = parser.parse_args()

    if args.budget:
        globals()["EVALUATION_BUDGET"] = args.budget

    instances = collect_instances()
    if not instances:
        print("error: no instance files found; check the paths in CSV_DIRS.")
        sys.exit(1)

    if args.quick:
        instances = [(n, p) for (n, p) in instances if n == QUICK_INSTANCE]
        n_runs = QUICK_N_RUNS
        print(f"== quick check: {QUICK_INSTANCE} only, {QUICK_N_RUNS} run(s) per algorithm ==")
    else:
        n_runs = args.runs if args.runs is not None else N_RUNS

    if args.instance:
        instances = [(n, p) for (n, p) in instances if n == args.instance]
        if not instances:
            print(f"error: instance {args.instance} not found")
            sys.exit(1)

    protocols = (["budget", "native"] if args.protocol == "both"
                 else [args.protocol])

    if args.algorithms:
        wanted = [a.strip() for a in args.algorithms.split(",")]
        unknown = [a for a in wanted if a not in ALG_ORDER]
        if unknown:
            print(f"error: unknown algorithm {unknown}. Choose from: {', '.join(ALG_ORDER)}")
            sys.exit(1)
        algorithms_to_run = [a for a in ALG_ORDER if a in wanted]
    else:
        algorithms_to_run = list(ALG_ORDER)

    print(f"== {len(instances)} instances x {len(algorithms_to_run)} algorithms "
          f"x {n_runs} runs x protocol {'+'.join(protocols)} ==")
    print(f"== budget protocol = {EVALUATION_BUDGET} solution evaluations; "
          f"native = {IIA_SA_ITERATIONS} iterations for IIA/SA, "
          f"{GA_IGA_GENERATIONS} generations for GA/IGA ==")
    print(f"== population {POP_SIZE}, initial solution GreedyBestOfSubset({SUBSET_SIZE}), "
          f"shared by every algorithm within a run ==")
    print()

    t_start = time.time()
    for protocol in protocols:
        done = load_done(protocol)
        if done:
            print(f"[{protocol}] {len(done)} runs already completed, skipping them (resuming)")
        for inst_name, inst_path in instances:
            instance = Instance.from_file(inst_path)
            print(f"--- [{protocol}] instance {inst_name} "
                  f"({instance.num_entities} entities / {instance.num_rooms} rooms / "
                  f"{instance.num_constraints} constraints) ---", flush=True)
            for alg_name in algorithms_to_run:
                # LNS and ALNS take no part in the native protocol; see BUDGET_ONLY_ALGORITHMS
                if protocol == "native" and alg_name in BUDGET_ONLY_ALGORITHMS:
                    continue
                for run_idx in range(1, n_runs + 1):
                    if (inst_name, alg_name, run_idx) in done:
                        continue
                    row = run_one(instance, alg_name, protocol, run_idx)
                    append_raw(protocol, row)
                    if run_idx == CONVERGENCE_RUN:
                        append_convergence(protocol, row)
                    mark = "feasible" if row["feasible"] else "infeasible"
                    print(f"  [{inst_name}] {alg_name:<10} run {run_idx}/{n_runs}: "
                          f"penalty {row['penalty']:.2f} ({mark}), "
                          f"{row['iterations']} iterations, "
                          f"{row['evaluations']} evaluations, "
                          f"{row['time']:.1f}s", flush=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for protocol in protocols:
        summary = make_summary(protocol)
        if not summary:
            continue
        path = save_summary(protocol, summary, timestamp)
        print_summary(protocol, summary)
        print(f"[{protocol}] detail: {raw_path(protocol)}")
        print(f"[{protocol}] summary: {path}")

    print(f"\ntotal time {(time.time() - t_start) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
