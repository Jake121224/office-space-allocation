# Office Space Allocation: A Modular Metaheuristic Framework

Zuming Chang, 20703575. MSc Computer Science (Artificial Intelligence),
University of Nottingham. Supervisor: Prof. Dario Landa-Silva.

This repository contains the source code, the raw experimental results and the diagnostic
scripts for the dissertation. It includes the recorded results and scripts accompanying the dissertation.

## Dissertation

[Read the MSc dissertation (PDF)](paper/dissertation.pdf).

The archived experiments contain **1,440 runs**: 1,040 under an equal evaluation budget and 400 under the original stopping settings. The framework compares 11 candidate algorithms plus two ablation variants on eight benchmark instances.

## Provenance

| Origin | What it contributed | How it is marked |
|---|---|---|
| Saxena (2023), MSc dissertation | Problem model, evaluation function, five constructive heuristics, iterative improvement, simulated annealing, and the eight benchmark instance files | `[SAXENA]` in the source |
| Zhang (2016), MSc dissertation | Genetic algorithm and improved genetic algorithm (ported from Java), and the interface-driven architecture | `[ZHANG]` in the source |
| This project | Everything else: the module structure, the evaluation-budget counter, large neighbourhood search, artificial bee colony, harmony search, the ablation variants, the diagnostics and all experiment and analysis scripts | `[NEW]` in the source |

Every module and every class in `osa/` carries one of these annotations, and so does
every function whose logic is derived from either source work. Trivial members such as
constructors and properties inherit the annotation of their enclosing class.

## Layout

```
osa/                      the framework, eleven modules
osa_notsharing_fixed/     a copy differing in one function only; see below
run_experiments.py        runs the full experiment under either protocol
analyse_results.py        statistical analysis and table generation
measure_diversity.py      population diversity measurement (Section 7.4.2)
profile_construction.py   reproduces the profiling of Section 4.4
make_figures.py           the flowcharts and the diversity plot
make_convergence_panels.py  the four convergence panel figures of Appendix A.4
test_module2..6.py        equivalence tests against Saxena's original scripts
diagnostics/              the NOTSHARING insertion-cost diagnostic; see its README
experiment_results/       raw CSVs, convergence data and analysis output
figures/                  generated figures
data/                     the eight benchmark instance files, read by every script
```

## Which code produced which result

This matters, because two versions of the insertion cost function exist.

- **Every result in Chapters 6 and 7 and in Appendices A and B was produced by `osa/`.**
- **`osa_notsharing_fixed/` is used only for the before-and-after comparison reported in
  Section 7.3.4.** It differs from `osa/` in exactly one function, `_insertion_cost` in
  `lns.py`, where one condition is added. It produced no other result in the dissertation.

The two must not be mixed. `diagnostics/fix_comparison.py` keeps them separate by
swapping only that one function at run time, so that everything else, including the
random number stream and the evaluation counter, is shared.

## Requirements

Python 3.9.6, with the versions used for all reported results:

```
numpy==2.0.2
scipy==1.13.1
pandas==2.3.3
matplotlib==3.9.4
```

Install with `pip install -r requirements.txt`.

## Setup

```bash
git clone https://github.com/Jake121224/office-space-allocation.git
cd office-space-allocation
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Use a separate copy of the repository for new experiments: the runner resumes existing
CSV records, and analysis commands can replace saved figures and tables.

## Reproducing the experiments

```
python3 run_experiments.py --protocol budget      # 1,040 runs, several hours
python3 run_experiments.py --protocol native      # 400 runs
python3 analyse_results.py                        # tables and statistics
python3 measure_diversity.py                      # Section 7.4.2 diversity data
python3 profile_construction.py                   # Section 4.4 profiling
python3 make_figures.py                           # flowcharts and diversity plot
python3 make_convergence_panels.py                # Appendix A.4 convergence panels
python3 diagnostics/minimal_example.py            # Section 7.3.4 minimal example
python3 diagnostics/run_diagnostic.py             # Section 7.3.4 diagnostic
python3 diagnostics/fix_comparison.py             # Section 7.3.4 fix comparison
python3 diagnostics/analyse_fix.py                # its statistics
```

Seeding is fixed throughout. The commands above support reproduction using the
recorded interpreter and library versions; exact numerical agreement has not been
independently verified for this GitHub release. `experiment_results/` already contains the output
of these runs, so the analysis scripts can be run without repeating the experiments.

The per-run console output of the campaign is not included, because every run it
reported appears in `raw_results_budget.csv` and `raw_results_native.csv` in full. The
one exception is `experiment_results/abc_before_fix.csv`, which holds the eighty runs of
the artificial bee colony made before the correction described below. Those runs are not
in the raw results files, and the means quoted in Section 5.6.1 come from them.
`lns_factorial.txt` and `lns_tune_second.txt` hold the parameter exploration of Section
6.6, which the scripts above likewise do not reproduce.

## Two defects found in this project's own code

Both are reported in the dissertation rather than silently corrected.

1. The first version of the artificial bee colony adaptation applied an extra relocation
   that is not part of the method. It was removed and the algorithm re-run before any
   result was reported. Section 5.6.1.
2. The insertion cost function used by both repair operators omits the NOTSHARING
   constraints of a room's existing occupants. This is present in the code that produced
   all reported large neighbourhood search results. It is diagnosed and measured in
   Section 7.3.4, and `osa_notsharing_fixed/` shows what closing it does.

## Attribution and reuse

The original standalone codebases and dissertations by Saxena and Zhang are not included.
This framework contains derived logic and benchmark data, attributed above and in the source.
No open-source license is granted by this repository; third-party material remains subject
to its original rights and permissions.
