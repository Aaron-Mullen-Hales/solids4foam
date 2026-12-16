#!/usr/bin/env python3
"""Write run.csv for one finished (or stopped) case.

    parse_run.py <caseDir> <method> <mesh> <N> <p> <exitCode> <wallSeconds> [peakRssKB]

Log parsing is tools/runlog.py (the same parser as for the laptop rows).
"""
import csv
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runlog  # noqa: E402

COLUMNS = ["method", "mesh", "N", "p", "status", "verified", "cells",
           "steps_converged", "steps", "newton_its", "krylov_its", "snes_reasons",
           "fnorm_final", "snes_rtol", "snes_atol", "snes_stol",
           "D_L1", "D_L2", "D_Linf", "sigma_L1", "sigma_L2", "sigma_Linf",
           "wall_s", "cpu_s", "peak_rss_MB", "exit_code", "host", "cpu", "slurm_job",
           "solver_rev", "note"]
NORMS = ["D_L1", "D_L2", "D_Linf", "sigma_L1", "sigma_L2", "sigma_Linf"]


def execution_time(case):
    """last OpenFOAM ExecutionTime (CPU seconds of the solver, without the
    process start-up) in the log, or "" """
    log = Path(case) / "log.solids4Foam"
    m = re.findall(r"^ExecutionTime = (\S+) s", log.read_text(errors="replace"), re.M) \
        if log.exists() else []
    return m[-1] if m else ""


def verify(case, r):
    """yes when: converged, 4 of 4 load steps converged, t = 1 written, six
    finite norms, the SNES tolerances of the benchmark. Else the reason."""
    why = []
    if r["status"] != "converged":
        why.append(r["status"])
    if not (str(r["steps"]) == "4" and str(r["steps_converged"]) == "4"):
        why.append(f"steps {r['steps_converged']}/{r['steps']}")
    if not (Path(case) / "1").is_dir():
        why.append("no time 1")
    try:
        if not all(math.isfinite(float(r[k])) for k in NORMS):
            why.append("non-finite norm")
    except ValueError:
        why.append("missing norm")
    if (r["snes_rtol"], r["snes_atol"], r["snes_stol"]) != ("1e-10", "1e-14", "1e-12"):
        why.append(f"tolerances {r['snes_rtol']}/{r['snes_atol']}/{r['snes_stol']}")
    return "yes" if not why else "no: " + "; ".join(why)


def main():
    case, method, mesh, N, p, rc, wall = sys.argv[1:8]
    peak = sys.argv[8] if len(sys.argv) > 8 else ""
    r = runlog.parse_log(case, mesh, N, method, p, rc, wall)
    cmd = (Path(case) / "command.txt").read_text()
    host = re.search(r"^host: (\S+); cpu: (.*?); slurm job: (\S+)", cmd, re.M)
    rev = re.search(r"^solver: \S+ @ (\S+ \(\d+) modified", cmd, re.M)
    r.update(method=method,
             peak_rss_MB=f"{int(peak) / 1024:.0f}" if peak.isdigit() else "",
             host=host.group(1) if host else "", cpu=host.group(2) if host else "",
             slurm_job=host.group(3) if host else "",
             solver_rev=(rev.group(1) + " modified)") if rev else "")
    r["cpu_s"] = execution_time(case)
    r["verified"] = verify(case, r)
    with open(Path(case) / "run.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerow(r)
    print(f"{method} {mesh} N{N} p{p}: {r['status']}, verified {r['verified']}, "
          f"D_L2={r['D_L2']}, sigma_L2={r['sigma_L2']}, wall={wall} s, "
          f"peak={r['peak_rss_MB']} MB")


if __name__ == "__main__":
    main()
