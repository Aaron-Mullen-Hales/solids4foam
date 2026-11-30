# Opt-in Krylov diagnostics (research)

`s4fKspGmresSdr.C` provides the opt-in GMRES-SDR KSP (`-ksp_type s4f_gmres_sdr`)
and an opt-in true-residual acceptance test installed on the SNES linear solver.
Nothing changes unless one of the environment variables below is set.

## Common true-residual stopping (`S4F_KSP_TRUE_ACCEPT=unprec`)

Left-preconditioned (L)GMRES stops on the preconditioned residual
`||B(b - Jx)||`. With a frozen approximate-Jacobian preconditioner that
estimate can be far from the true residual (true `||b - Jx||/||b||` of order
one at the native stop), so iteration counts are not comparable between
preconditioners. With

```
S4F_KSP_TRUE_ACCEPT=unprec        # stop when ||b - Amat x|| <= max(rtol ||b||, abstol)
S4F_KSP_TRUE_EVERY=10             # optional: check every 10 iterations (default 1)
```

the solve stops on the true residual of the KSP Amat (the MFFD Newton operator
under `-snes_mf_operator`), evaluated with `KSPBuildResidual` (one extra Amat
product per check, no preconditioner application; PETSc event `S4F_TrueChk`).

Per accepted solve it prints

```
S4F_TrueUnprec its <n> true <||r||/||b||> native <preconditioned ratio> nativeStopIt <k> nativeStopTrue <true residual at k>
```

where `nativeStopIt` is the iteration at which the default test would have
stopped. Unconverged exits print `S4F_TrueUnprecFail ... reason <...>`; a
NaN/Inf true residual returns `KSP_DIVERGED_NANORINF`.

Cost: each check is one extra Amat product (about 30–40 % of solve time when
checking every iteration; about 9–14 % with `S4F_KSP_TRUE_EVERY=10`).
Report timings under this rule separately from timings under the native rule.

## Reproduce

```
# build (any OpenFOAM v2312 + PETSc environment used for solids4foam)
cd src/solids4FoamModels && wmake libso
# run a case that uses PETSc SNES with -snes_mf_operator, e.g. the Cook membrane
S4F_KSP_TRUE_ACCEPT=unprec solids4Foam > log.solids4Foam
grep S4F_TrueUnprec log.solids4Foam       # one line per linear solve
```

Check: with neither variable set, the per-solve iteration sequence must equal
that of a build without this code.
