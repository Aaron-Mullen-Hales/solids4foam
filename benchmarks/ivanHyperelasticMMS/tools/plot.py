#!/usr/bin/env python3
"""Accuracy plots of the benchmark from results/benchmark_runs.csv.

    python3 tools/plot.py

results/plots/accuracy_<hex|tet>_<L2|Linf>.png (and .pdf): rows p = 1, 2, 3;
columns displacement and stress error; in every panel the four methods on the
same meshes, error against h = (1/cells)^(1/3), with a reference slope h^(p+1)
(displacement) and h^p (stress). Only verified cases are plotted.
results/plots/wall_time_<hex|tet>.png: wall time against cells (diagnostic:
one core per case, but node load and CPU type are not controlled).
results/plots/time_vs_error_<hex|tet>[_Linf].png (and .pdf): displacement
error against the solver's CPU time (OpenFOAM ExecutionTime, serial; wall
time where a case has none), one graph per mesh type; colour = method, marker = p,
each line from the coarsest to the finest mesh. Cases reused from the laptop
study (source column) are drawn with open markers.
"""
import csv
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCH = Path(__file__).resolve().parent.parent
RES = Path(os.environ.get("RESULTS_DIR", BENCH / "results"))
OUT = RES / "plots"
METHODS = ["compact1", "compact2", "compact2_fast", "kexact", "mls"]   # fixed order
LABEL = {"compact1": "Compact 1 (coupled)", "compact2": "Compact 2 (eliminated)",
         "compact2_fast": "Compact 2, fast settings",
         "kexact": "k-exact LS", "mls": "MLS"}
# Okabe-Ito colours (colour-blind safe) plus marker and line style per method
STYLE = {"compact1": dict(color="#0072B2", marker="o", ls="-", mfc="none", ms=7),
         "compact2": dict(color="#D55E00", marker="x", ls="--", ms=7),
         "compact2_fast": dict(color="#E69F00", marker="D", ls="--", mfc="none", ms=6),
         "kexact": dict(color="#009E73", marker="s", ls="-.", mfc="none", ms=6),
         "mls": dict(color="#CC79A7", marker="^", ls=":", mfc="none", ms=6)}

rows = [r for r in csv.DictReader(open(RES / "benchmark_runs.csv")) if r["verified"] == "yes"]
series = defaultdict(list)
for r in rows:
    series[(r["mesh"], r["method"], r["p"])].append(r)
for s in series.values():
    s.sort(key=lambda r: int(r["cells"]))
h = lambda r: float(r["cells"]) ** (-1 / 3)
OUT.mkdir(parents=True, exist_ok=True)


def slope(ax, xs, ys, k):
    """reference triangle h^k under the lowest curve, at the fine end"""
    x1, x0 = min(xs), min(xs) * 1.8
    y1 = min(ys) * 0.45
    ax.loglog([x0, x1, x0, x0], [y1 * (x0 / x1) ** k, y1, y1, y1 * (x0 / x1) ** k],
              color="0.45", lw=0.8)
    ax.text(x0 * 1.04, y1 * (x0 / x1) ** (k / 2), f"{k}", color="0.35", fontsize=8, va="center")


made = []
for mesh in ("hex", "tet"):
    for norm in ("L2", "Linf"):
        fig, axes = plt.subplots(3, 2, figsize=(10, 11), constrained_layout=True, squeeze=False)
        any_data = False
        for i, p in enumerate(("1", "2", "3")):
            for j, (q, name, order) in enumerate(((f"D_{norm}", "displacement error [m]", int(p) + 1),
                                                  (f"sigma_{norm}", "stress error [Pa]", int(p)))):
                ax = axes[i][j]
                xs_all, ys_all = [], []
                for m in METHODS:
                    s = series.get((mesh, m, p), [])
                    if not s:
                        continue
                    xs, ys = [h(r) for r in s], [float(r[q]) for r in s]
                    ax.loglog(xs, ys, lw=1.6, label=LABEL[m], **STYLE[m])
                    xs_all += xs; ys_all += ys
                if xs_all:
                    any_data = True
                    slope(ax, xs_all, ys_all, order)
                ax.set_title(f"p = {p}: {name.split(' [')[0]}, {norm}", fontsize=10)
                ax.set_xlabel("h = (1/cells)^(1/3)")
                ax.set_ylabel(name)
                ax.grid(True, which="major", color="0.9", lw=0.6)
                ax.invert_xaxis()
        if not any_data:
            plt.close(fig); continue
        handles, labels = [], []
        for ax in axes.flat:
            for hd, lb in zip(*ax.get_legend_handles_labels()):
                if lb not in labels:
                    handles.append(hd); labels.append(lb)
        order = [labels.index(LABEL[m]) for m in METHODS if LABEL[m] in labels]
        fig.legend([handles[k] for k in order], [labels[k] for k in order],
                   loc="outside upper center", ncol=3, frameon=False)
        fig.suptitle(f"Neo-Hookean manufactured solution, {mesh} meshes, {norm} error norms "
                     "(serial, same meshes for every method)", fontsize=11)
        for ext in ("png", "pdf"):
            f = OUT / f"accuracy_{mesh}_{norm}.{ext}"
            fig.savefig(f, dpi=150)
        made.append(f"accuracy_{mesh}_{norm}.png")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True, sharey=True)
    any_data = False
    for ax, p in zip(axes, ("1", "2", "3")):
        for m in METHODS:
            s = [r for r in series.get((mesh, m, p), []) if r.get("wall_s")]
            if s:
                any_data = True
                ax.loglog([float(r["cells"]) for r in s], [float(r["wall_s"]) for r in s],
                          lw=1.4, label=LABEL[m], **STYLE[m])
        ax.set_title(f"p = {p}", fontsize=10)
        ax.set_xlabel("cells")
        ax.grid(True, which="major", color="0.9", lw=0.6)
    axes[0].set_ylabel("wall time [s] (diagnostic)")
    if any_data:
        h_, l_ = axes[-1].get_legend_handles_labels()
        fig.legend(h_, l_, loc="outside upper center", ncol=4, frameon=False)
        fig.suptitle(f"Wall time, {mesh} meshes, one core per case (diagnostic only)", fontsize=11)
        fig.savefig(OUT / f"wall_time_{mesh}.png", dpi=150)
        made.append(f"wall_time_{mesh}.png")
    plt.close(fig)
PMARK = {"1": "o", "2": "s", "3": "^"}
for mesh in ("hex", "tet"):
    for norm, suffix in (("L2", ""), ("Linf", "_Linf")):
        fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
        any_data = False
        for m in METHODS:
            for p in ("1", "2", "3"):
                s = [r for r in series.get((mesh, m, p), []) if r.get("cpu_s") or r.get("wall_s")]
                if not s:
                    continue
                any_data = True
                xs = [float(r.get("cpu_s") or r["wall_s"]) for r in s]
                ys = [float(r[f"D_{norm}"]) for r in s]
                c = STYLE[m]["color"]
                ax.loglog(xs, ys, color=c, lw=1.3, ls="-", zorder=2)
                for r, x, y in zip(s, xs, ys):
                    reused = r.get("source", "").startswith("laptop")
                    ax.loglog([x], [y], marker=PMARK[p], color=c, ms=7, ls="none", zorder=3,
                              mfc="white" if reused else c, mec=c, mew=1.3)
        if not any_data:
            plt.close(fig); continue
        from matplotlib.lines import Line2D
        h1 = [Line2D([], [], color=STYLE[m]["color"], lw=2, label=LABEL[m]) for m in METHODS
              if any(series.get((mesh, m, p)) for p in "123")]
        h2 = [Line2D([], [], color="0.3", marker=PMARK[p], ls="none", ms=7, label=f"p = {p}")
              for p in "123"]
        if any(r.get("source", "").startswith("laptop") for r in rows if r["mesh"] == mesh):
            h2.append(Line2D([], [], color="0.3", marker="o", mfc="white", ls="none", ms=7,
                             label="reused laptop run"))
        leg = ax.legend(handles=h1, loc="upper right", frameon=False, title="method")
        ax.add_artist(leg)
        ax.legend(handles=h2, loc="lower left", frameon=False, title="order")
        ax.set_xlabel("solver CPU time [s] (OpenFOAM ExecutionTime; serial, one core per case)")
        ax.set_ylabel(f"displacement error, {norm} [m]")
        ax.set_title(f"Neo-Hookean manufactured solution, {mesh} meshes: "
                     f"displacement error ({norm}) vs time", fontsize=11)
        ax.grid(True, which="major", color="0.9", lw=0.6)
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"time_vs_error_{mesh}{suffix}.{ext}", dpi=150)
        made.append(f"time_vs_error_{mesh}{suffix}.png")
        plt.close(fig)
print("wrote", ", ".join(str(OUT / f) for f in made) if made else "no verified cases to plot")
