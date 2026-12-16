#!/usr/bin/env python3
"""Compile the benchmark results.

    python3 tools/collect.py [--max-n 20] [--reuse-laptop]

--max-n N        only meshes with N <= this (e.g. a reduced matrix)
--reuse-laptop   a compact case without a run of its own takes the verified
                 laptop row (reference/laptop_compact_rows.csv) on a mesh with
                 the same cell count; its source column says so, and its wall
                 time is from the laptop study (other settings and load)

Reads every $WORK_ROOT/runs/<method>/p<p>/<mesh>/N<N>/run.csv and writes, in
results/:
  benchmark_runs.csv   one row per case of the matrix (4 methods x 3 orders x
                       16 meshes = 192), including cases not run yet
                       (status not_run) or running (status running/incomplete)
  observed_orders.csv  rates between successive verified meshes of a series,
                       with h = (1/cells)^(1/3) (hex: 1/N)
  checks.csv           (a) Compact 1 vs Compact 2 on the same mesh and p
                       (same discrete solution: the norms should agree to
                       round-off); (b) compact rows vs the laptop rows
                       (reference/laptop_compact_rows.csv) where the mesh has
                       the same cell count
  summary.txt          counts and every unverified case with its reason
"""
import csv
import math
import os
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("WORK_ROOT", BENCH / "work"))
RES = Path(os.environ.get("RESULTS_DIR", BENCH / "results"))
METHODS = ["compact1", "compact2", "compact2_fast", "kexact", "mls"]
MESHES = {"hex": [5, 10, 15, 20, 25, 30, 35, 40, 45], "tet": [5, 10, 15, 20, 25, 30, 35]}
NORMS = ["D_L1", "D_L2", "D_Linf", "sigma_L1", "sigma_L2", "sigma_Linf"]


def read_csv(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def mesh_cells():
    f = WORK / "meshes" / "mesh_counts.csv"
    return {(r["mesh"], int(r["N"])): r["cells"] for r in read_csv(f)} if f.exists() else {}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-n", type=int, default=0)
    ap.add_argument("--reuse-laptop", action="store_true")
    a = ap.parse_args()
    if a.max_n:
        for k in MESHES:
            MESHES[k] = [N for N in MESHES[k] if N <= a.max_n]
    RES.mkdir(exist_ok=True)
    cells = mesh_cells()
    lapf = BENCH / "reference" / "laptop_compact_rows.csv"
    laptop = {(r["variant"], r["mesh"], int(r["N"]), r["p"]): r
              for r in read_csv(lapf) if r.get("verified") == "yes"} if lapf.exists() else {}
    rows, cols = [], None
    for m in METHODS:
        for p in (1, 2, 3):
            for mesh, Ns in MESHES.items():
                for N in Ns:
                    d = WORK / "runs" / m / f"p{p}" / mesh / f"N{N}"
                    f = d / "run.csv"
                    if f.exists():
                        r = read_csv(f)[0]
                        cols = cols or list(r.keys())
                        r["run_dir"] = str(d.relative_to(WORK))
                        r["source"] = "this benchmark"
                        if not r.get("cpu_s"):      # run.csv from before the cpu_s column
                            sys.path.insert(0, str(BENCH / "tools"))
                            from parse_run import execution_time
                            r["cpu_s"] = execution_time(d)
                    elif (a.reuse_laptop and (m, mesh, N, str(p)) in laptop
                          and str(laptop[(m, mesh, N, str(p))]["cells"]) == str(cells.get((mesh, N)))):
                        L = laptop[(m, mesh, N, str(p))]
                        r = {k: L.get(k, "") for k in ["mesh", "N", "p", "status", "verified", "cells",
                                                         "steps_converged", "steps", "newton_its",
                                                         "krylov_its", "snes_rtol", "snes_atol",
                                                         "snes_stol"] + NORMS}
                        r.update(method=m, wall_s=L.get("diag_wall_s", ""),
                                 peak_rss_MB=L.get("diag_peak_footprint_MB", ""),
                                 source="laptop study (reused; " + L.get("revision", "") + ")",
                                 run_dir="")
                    else:
                        status = "not_run"
                        if d.exists():
                            status = "running_or_incomplete"
                        r = dict(method=m, mesh=mesh, N=str(N), p=str(p), status=status,
                                 verified="no: " + status, cells=cells.get((mesh, N), ""),
                                 run_dir="", source="")
                    rows.append(r)
    cols = (cols or ["method", "mesh", "N", "p", "status", "verified", "cells"] + NORMS)
    if "cpu_s" not in cols:
        cols.insert(cols.index("wall_s") + 1 if "wall_s" in cols else len(cols), "cpu_s")
    cols += ["source", "run_dir"]
    with open(RES / "benchmark_runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if r["verified"] == "yes"]
    key = {(r["method"], r["mesh"], int(r["N"]), r["p"]): r for r in ok}

    # observed orders
    orders = []
    for m in METHODS:
        for p in ("1", "2", "3"):
            for mesh, Ns in MESHES.items():
                s = [key[(m, mesh, N, p)] for N in Ns if (m, mesh, N, p) in key]
                for a, b in zip(s, s[1:]):
                    ha, hb = float(a["cells"]) ** (-1 / 3), float(b["cells"]) ** (-1 / 3)
                    o = dict(method=m, mesh=mesh, p=p, N_from=a["N"], N_to=b["N"])
                    for q in NORMS:
                        try:
                            o[q] = f"{math.log(float(a[q]) / float(b[q])) / math.log(ha / hb):.2f}"
                        except (ValueError, ZeroDivisionError):
                            o[q] = ""
                    orders.append(o)
    with open(RES / "observed_orders.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["method", "mesh", "p", "N_from", "N_to"] + NORMS)
        w.writeheader()
        w.writerows(orders)

    # checks
    def reldiff(a, b):
        return max(abs(float(a[q]) - float(b[q])) / abs(float(b[q])) for q in NORMS)

    checks = []
    for (m, mesh, N, p), r in sorted(key.items()):
        if m == "compact1" and ("compact2", mesh, N, p) in key:
            checks.append(dict(check="compact1_vs_compact2", mesh=mesh, N=N, p=p,
                               method="compact1/compact2", cells=r["cells"],
                               max_rel_diff=f"{reldiff(r, key[('compact2', mesh, N, p)]):.2e}"))
    for (m, mesh, N, p), r in sorted(key.items()):
        if m == "compact2_fast" and ("compact2", mesh, N, p) in key:
            checks.append(dict(check="compact2_fast_vs_compact2", mesh=mesh, N=N, p=p,
                               method="compact2_fast/compact2", cells=r["cells"],
                               max_rel_diff=f"{reldiff(r, key[('compact2', mesh, N, p)]):.2e}"))
    lap = BENCH / "reference" / "laptop_compact_rows.csv"
    if lap.exists():
        for L in read_csv(lap):
            if L.get("verified") != "yes":
                continue
            k = (L["variant"], L["mesh"], int(L["N"]), L["p"])
            if (k in key and str(key[k]["cells"]) == str(L["cells"])
                    and key[k].get("source") == "this benchmark"):
                checks.append(dict(check="hpc_vs_laptop", mesh=k[1], N=k[2], p=k[3], method=k[0],
                                   cells=L["cells"], max_rel_diff=f"{reldiff(key[k], L):.2e}"))
    with open(RES / "checks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["check", "method", "mesh", "N", "p", "cells", "max_rel_diff"])
        w.writeheader()
        w.writerows(checks)

    # summary
    lines = [f"cases: {len(rows)}; verified: {len(ok)} "
             f"({sum(1 for r in ok if r.get('source', '').startswith('laptop'))} reused from the laptop study)"]
    for m in METHODS:
        n = sum(1 for r in ok if r["method"] == m)
        lines.append(f"  {m}: {n} of {3 * sum(len(v) for v in MESHES.values())} verified")
    worst = {}
    for c in checks:
        worst[c["check"]] = max(worst.get(c["check"], 0.0), float(c["max_rel_diff"]))
    for c, v in worst.items():
        lines.append(f"largest relative norm difference, {c}: {v:.2e} "
                     f"({sum(1 for x in checks if x['check'] == c)} pairs)")
    lines.append("not verified:")
    for r in rows:
        if r["verified"] != "yes":
            lines.append(f"  {r['method']} {r['mesh']} N{r['N']} p{r['p']}: {r['verified']}"
                         + (f" ({r.get('note', '')[:120]})" if r.get("note") else ""))
    (RES / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:8]))
    print(f"wrote {RES}/benchmark_runs.csv, observed_orders.csv, checks.csv, summary.txt")


if __name__ == "__main__":
    main()
