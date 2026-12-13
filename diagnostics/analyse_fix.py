"""
Statistics for the paired before-and-after comparison.

Usage:
    cd "final code"
    python3 diagnostics/analyse_fix.py
Input:  diagnostics/out/fix_comparison_raw.csv
Output: a table on the terminal and diagnostics/out/fix_comparison_stats.txt
"""
import csv, os, statistics, collections
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
raw = list(csv.DictReader(open(os.path.join(HERE, "out", "fix_comparison_raw.csv"))))
for r in raw:
    r["penalty"] = float(r["penalty"]); r["feasible"] = int(r["feasible"])
    r["time_s"] = float(r["time_s"]); r["seed"] = int(r["seed"])

lines = []
def out(s=""):
    print(s); lines.append(s)

out("NOTSHARING insertion cost fix: paired comparison (same seed, same parameters, same 500,000 evaluation budget)")
out("before = osa/ (the version every reported result came from); after = the same, with _insertion_cost alone changed")
out()
hdr = (f"{'instance':11s} {'config':12s} {'n':>3s} {'mean before':>12s} {'mean after':>12s} "
       f"{'paired diff':>12s} {'better':>7s} {'worse':>6s} {'feas bef':>9s} {'feas aft':>9s} "
       f"{'p(Wilcoxon)':>12s} {'s before':>9s} {'s after':>8s}")
out(hdr); out("-" * len(hdr))

groups = collections.OrderedDict()
for r in raw:
    groups.setdefault((r["instance"], r["algorithm"]), []).append(r)

alldiffs = []
for (inst, alg), rs in groups.items():
    b = sorted([r for r in rs if r["version"] == "before"], key=lambda r: r["seed"])
    a = sorted([r for r in rs if r["version"] == "after"], key=lambda r: r["seed"])
    assert [x["seed"] for x in b] == [x["seed"] for x in a]
    d = [x["penalty"] - y["penalty"] for y, x in zip(b, a)]     # negative means the fixed version is better
    alldiffs += d
    try:
        p = wilcoxon(d).pvalue if any(abs(v) > 1e-9 for v in d) else float("nan")
    except Exception:
        p = float("nan")
    out(f"{inst:11s} {alg:12s} {len(b):3d} "
        f"{statistics.mean(r['penalty'] for r in b):11.1f} "
        f"{statistics.mean(r['penalty'] for r in a):11.1f} "
        f"{statistics.mean(d):10.1f} "
        f"{sum(1 for v in d if v < -1e-9):5d} {sum(1 for v in d if v > 1e-9):5d} "
        f"{sum(r['feasible'] for r in b):5d}/{len(b):<2d} "
        f"{sum(r['feasible'] for r in a):5d}/{len(a):<2d} "
        f"{p:12.4f} "
        f"{statistics.mean(r['time_s'] for r in b):6.1f} "
        f"{statistics.mean(r['time_s'] for r in a):6.1f}")

out("-" * len(hdr))
for inst in sorted({r["instance"] for r in raw}):
    b = [r for r in raw if r["instance"] == inst and r["version"] == "before"]
    a = [r for r in raw if r["instance"] == inst and r["version"] == "after"]
    out(f"{inst:11s} all configurations  mean before {statistics.mean(r['penalty'] for r in b):8.1f} "
        f"after {statistics.mean(r['penalty'] for r in a):8.1f}  "
        f"feasible {sum(r['feasible'] for r in b)}/{len(b)} -> {sum(r['feasible'] for r in a)}/{len(a)}")

nb = sum(1 for v in alldiffs if v < -1e-9); nw = sum(1 for v in alldiffs if v > 1e-9)
out()
out(f"across all {len(alldiffs)} paired runs: the fixed version is better {nb} times, "
    f"worse {nw} times, tied {len(alldiffs)-nb-nw} times")
out(f"mean paired difference {statistics.mean(alldiffs):.1f} (negative favours the fix), "
    f"median {statistics.median(alldiffs):.1f}")
try:
    out(f"Wilcoxon over all pairs, p = {wilcoxon(alldiffs).pvalue:.3e}")
except Exception as e:
    out(f"the overall test could not be run: {e}")
out()
out("Note: this comparison covers two instances (nott and s000_v000), four LNS")
out("      configurations and ten seeds. The conclusion applies to that range only")
out("      and is not extrapolated to the other six instances or other settings.")

open(os.path.join(HERE, "out", "fix_comparison_stats.txt"), "w").write("\n".join(lines) + "\n")
