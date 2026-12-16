#!/usr/bin/env python3
"""Parse one run of the study into a CSV row (shared by parse_run.py and
collect_results.py). Nothing is filled in that the files do not state.

Columns (in order, see COLUMNS):
  sweep            label of the batch (collect_results.py), e.g. partial_2026-12-14
  mesh, N, variant, p, status
  cells_expected   Ivan's cell count (hex: N^3; tet: the counts in his brief)
  cells_observed   cells of our mesh (meshes/mesh_counts.csv)
  cells            cells of the mesh the run used (its polyMesh/owner, or, when
                   the polyMesh is not archived, the count in its command.txt)
  steps_converged, steps, newton_its (sum over the load increments),
  krylov_its (sum)
  snes_reasons     SNES converged reason and iterations of each load
                   increment, in order, e.g. CONVERGED_FNORM_ABS(4);...
  fnorm_initial_last_step, fnorm_final
                   first and last "SNES Function norm" of the last increment
                   in the log (for a stopped run: the last one printed)
  snes_rtol, snes_atol, snes_stol (as reported by -snes_view)
  D_L1, D_L2, D_Linf, sigma_L1, sigma_L2, sigma_Linf
                   volume-weighted error norms at the last time written
  wall_s, peak_rss_MB, exit_code, note

status: converged (every increment converged and the run ended), not_converged,
guard_stopped (exit 99, memory guard), failed, or - for runs that were not
started - skipped_after_guard / blocked_mesh_count (written by run.sh).
"""
import csv
import re
from pathlib import Path

COLUMNS = [
    "sweep", "mesh", "N", "variant", "p", "status",
    "cells_expected", "cells_observed", "cells",
    "steps_converged", "steps", "newton_its", "krylov_its",
    "snes_reasons", "fnorm_initial_last_step", "fnorm_final",
    "snes_rtol", "snes_atol", "snes_stol",
    "D_L1", "D_L2", "D_Linf", "sigma_L1", "sigma_L2", "sigma_Linf",
    "wall_s", "peak_rss_MB", "exit_code", "note",
]


def mesh_counts(here):
    """(mesh, N) -> (expected, observed) from meshes/mesh_counts.csv"""
    f = Path(here) / "meshes" / "mesh_counts.csv"
    out = {}
    if f.exists():
        for r in csv.DictReader(open(f)):
            out[(r["mesh"], str(r["N"]))] = (r["expected"], r["cells"])
    return out


def parse_log(case, mesh, N, variant, p, rc, wall):
    """Row of a run that was started (case has log.solids4Foam)."""
    case = Path(case)
    log = (case / "log.solids4Foam").read_text(errors="replace")
    owner = case / "constant/polyMesh/owner"
    m = re.search(r"nCells:\s*(\d+)", owner.read_text(errors="replace")) \
        if owner.exists() else None
    nCells = m.group(1) if m else ""
    if not nCells and (case / "command.txt").exists():
        # the polyMesh is not archived: the count recorded when the run started
        c = re.search(r"^mesh: .*\((\d+) cells", (case / "command.txt").read_text(), re.M)
        nCells = c.group(1) if c else ""

    results = re.findall(
        r"Nonlinear solve (converged|did not converge) due to (\S+) iterations (\d+)",
        log)
    converged = [r for r in results if r[0] == "converged"]
    diverged = [r for r in results if r[0] != "converged"]
    krylov = sum(int(k) for k in re.findall(
        r"Linear solve converged due to \S+ iterations (\d+)", log))
    steps = len(re.findall(r"^Time = ", log, re.M))
    tol = re.search(
        r"^\s*tolerances: relative=(\S+), absolute=(\S+), solution=(\S+)", log, re.M)

    # Function norms of the last increment: after the last "Time =" line
    last = log[[mm.start() for mm in re.finditer(r"^Time = ", log, re.M)][-1]:] \
        if steps else log
    norms = re.findall(r"^\s*\d+ SNES Function norm (\S+)", last, re.M)

    def last_norms(title):
        b = re.findall(title + r"[^\n]*\n\s*Magnitude:\s*(\S+)\s+(\S+)\s+(\S+)", log)
        return b[-1] if b else ("", "", "")

    D = last_norms(r"Displacement error norms: volume-weighted")
    S = last_norms(r"Stress error norms: volume-weighted")
    peak = re.search(r"(?:p4_guard|memory_guard): peak rss (\d+) kB", log)
    reachedEnd = re.search(r"^End\s*$", log, re.M) is not None
    fatal = re.search(r"--> FOAM FATAL ERROR[^\n]*\n+(.*)", log)

    rc = int(rc)
    if rc == 99:
        status = "guard_stopped"
    elif diverged:
        status = "not_converged"
    elif rc == 0 and reachedEnd and len(converged) == steps and steps > 0:
        status = "converged"
    else:
        status = "failed"

    note = ""
    cmd = case / "command.txt"
    accepted = cmd.exists() and "mesh_count_accepted" in cmd.read_text()
    if fatal:
        note = fatal.group(1).strip()[:200]
    elif diverged:
        note = ";".join(f"{r} after {i}" for _, r, i in diverged)
    elif status == "guard_stopped":
        g = re.search(r"(?:p4_guard|memory_guard): stopping[^\n]*", log)
        note = g.group(0) if g else "stopped by the memory guard"

    return dict(
        mesh=mesh, N=N, variant=variant, p=p, status=status,
        cells=nCells,
        steps_converged=len(converged), steps=steps,
        newton_its=sum(int(i) for _, _, i in results),
        krylov_its=krylov,
        snes_reasons=";".join(f"{r}({i})" for _, r, i in results),
        fnorm_initial_last_step=norms[0] if norms else "",
        fnorm_final=norms[-1] if norms else "",
        snes_rtol=tol.group(1) if tol else "", snes_atol=tol.group(2) if tol else "",
        snes_stol=tol.group(3) if tol else "",
        D_L1=D[0], D_L2=D[1], D_Linf=D[2],
        sigma_L1=S[0], sigma_L2=S[1], sigma_Linf=S[2],
        wall_s=wall, peak_rss_MB=f"{int(peak.group(1)) / 1024:.0f}" if peak else "",
        exit_code=rc,
        note=("mesh count differs from Ivan's (run with --accept-mesh-count); "
              if accepted else "") + note,
    )


def finished_line(case):
    """(exit code, wall seconds) from the 'finished:' line of command.txt"""
    f = Path(case) / "command.txt"
    if f.exists():
        m = re.search(r"finished: .* exit=(\d+) wall=(\d+) s", f.read_text())
        if m:
            return m.group(1), m.group(2)
    return None


def complete(row, counts):
    """Fill the cell-count columns and order the row."""
    e, o = counts.get((row["mesh"], str(row["N"])), ("", ""))
    row.setdefault("cells_expected", e)
    row.setdefault("cells_observed", o)
    if not row["cells_expected"]:
        row["cells_expected"] = e
    if not row["cells_observed"]:
        row["cells_observed"] = o
    return {k: row.get(k, "") for k in COLUMNS}


def write_row(path, row):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerow(row)
