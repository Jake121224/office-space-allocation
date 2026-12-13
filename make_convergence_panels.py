"""
Rearranges the per-instance convergence plots into 2x2 panels for the appendix.

Layout only, not data: it reads the same
experiment_results/convergence_<protocol>.csv that analyse_results.py reads, and
draws the same curves in the same colours on the same logarithmic axis. Three
things differ:
  1. four instances to a figure, which saves pages (the supervisor asked for
     four per page);
  2. one figure-level legend shared by the four panels instead of four copies;
  3. font sizes adjusted for the reduced size, so the text is still legible at
     16 cm wide.

Usage: python3 make_convergence_panels.py
Output: experiment_results/analysis/convergence_panel_<protocol>_<n>.png
"""

import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "experiment_results")
OUT_DIR = os.path.join(RESULTS_DIR, "analysis")

# as in analyse_results.py
ALG_ORDER = ["IIA", "SA", "GA", "IGA", "IGA-Fixed",
             "IGA-NormOnly", "IGA-PenOnly",
             "ABC", "HS",
             "LNS", "ALNS", "LNS-tuned", "ALNS-tuned"]
COLOURS = {"IIA": "#4C72B0", "SA": "#DD8452", "GA": "#55A868",
           "IGA": "#C44E52", "IGA-Fixed": "#8172B3"}

# Figure 7.1 in the main text already shows nott under the budget protocol, so
# the appendix does not repeat it
SKIP = {("budget", "nott")}


def load(protocol):
    path = os.path.join(RESULTS_DIR, f"convergence_{protocol}.csv")
    data = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            data[r["instance"]][r["algorithm"]].append(
                (int(r["evaluations"]), float(r["penalty"])))
    return data


def panels(protocol):
    data = load(protocol)
    names = [i for i in sorted(data) if (protocol, i) not in SKIP]
    groups = [names[i:i + 4] for i in range(0, len(names), 4)]
    written = []

    for gi, group in enumerate(groups, start=1):
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2))
        flat = axes.ravel()
        handles, labels = [], []

        for ax, inst in zip(flat, group):
            for alg in ALG_ORDER:
                if alg not in data[inst]:
                    continue
                pts = sorted(data[inst][alg])
                line, = ax.plot([p[0] for p in pts], [p[1] for p in pts],
                                label=alg, color=COLOURS.get(alg),
                                linewidth=1.0)
                if alg not in labels:
                    handles.append(line)
                    labels.append(alg)
            ax.set_title(inst, fontsize=8)
            ax.set_yscale("log")
            ax.grid(True, alpha=0.3, which="both")
            ax.tick_params(labelsize=6)
            ax.xaxis.get_offset_text().set_fontsize(6)

        for ax in flat[len(group):]:
            ax.set_visible(False)

        # axis labels only on the outer edge, to keep the panels uncluttered
        for ax in flat[:len(group)]:
            ax.set_xlabel("Solution evaluations", fontsize=7)
            ax.set_ylabel("Penalty", fontsize=7)

        ncol = 5 if len(labels) <= 5 else 7
        fig.legend(handles, labels, loc="lower center", ncol=ncol,
                   frameon=False, fontsize=7,
                   bbox_to_anchor=(0.5, -0.005))
        fig.tight_layout(rect=(0, 0.06 if len(labels) <= 7 else 0.11, 1, 1))

        out = os.path.join(OUT_DIR, f"convergence_panel_{protocol}_{gi}.png")
        fig.savefig(out, dpi=150)
        plt.close(fig)
        written.append(out)
        print(f"{out}  {group}")

    return written


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    for p in ("budget", "native"):
        panels(p)
