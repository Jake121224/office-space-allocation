# diagnostics/: the NOTSHARING insertion-cost defect

Everything in this directory is read-only diagnosis. None of it changes the
behaviour of `osa/`, and every main result in Chapter 7 was produced by `osa/`.

## Files

| File | What it does |
|---|---|
| `refeval.py` | Reference evaluator. It differs from the full evaluator in `osa` in one respect: NOTSHARING occupancy counts allocated entities only, so it handles partial solutions correctly. Its correctness is checked against 300 complete solutions, digit for digit. |
| `minimal_example.py` | The minimal case: A has a room to itself and holds a NOTSHARING constraint, and inserting B reports an increment of -6.00 where the true increment is +494.00. |
| `diag_repair.py` | The instrumented repair operator. Selection, random number consumption and budget consumption match the original line for line; it only records the true values in addition. |
| `run_diagnostic.py` | The diagnostic itself: 2 instances x 2 algorithms x 3 seeds, sampled in an early, a middle and a late window. |
| `fix_comparison.py` | The paired before-and-after comparison. Only `_insertion_cost` is swapped at run time; everything else is shared. |
| `analyse_fix.py` | The paired statistics of that comparison. |
| `out/records_*.csv` | Every insertion decision, raw. |
| `out/summary.csv` | The summary of the diagnostic. |
| `out/equivalence.txt` | The equivalence assertions: the instrumented operator must give the same solution, the same penalty and the same evaluation count as the original. |
| `out/fix_comparison_raw.csv` | Every run of the before-and-after comparison. |
| `out/fix_comparison_stats.txt` | The statistics of that comparison. |

## Reproducing

```
cd "final code"
python3 diagnostics/minimal_example.py     # the minimal case, seconds
python3 diagnostics/run_diagnostic.py      # the diagnostic, about 20 minutes
python3 diagnostics/fix_comparison.py      # the paired comparison, about 3 hours
python3 diagnostics/analyse_fix.py         # its statistics
```

## Which code produced which result

- Every number in the tables of Chapter 7 and Appendices A and B came from `osa/`.
- The `after` column of the fix comparison came from `_insertion_cost` in
  `osa_notsharing_fixed/lns.py`.
- The two must not be mixed. The fixed version produced no main result in the
  dissertation.
