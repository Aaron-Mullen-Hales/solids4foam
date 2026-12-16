#!/usr/bin/env python3
"""make_variant.py <new> <base> [opt:<petsc option> <value>]... [sp:<line>]...
Copy methods/<base> to methods/<new>, adding PETSc options to the options
block of fvSolution and entries to the compactCoefficientSolver block of
solidProperties (c2speed experiments)"""
import sys, re
from pathlib import Path
M = Path(__file__).resolve().parent.parent / 'methods'
new, base = sys.argv[1:3]
(M / new).mkdir(exist_ok=True)
fv = (M / base / 'fvSolution').read_text()
sp = (M / base / 'solidProperties').read_text()
for a in sys.argv[3:]:
    if a.startswith('opt:'):
        k, v = a[4:].split('=', 1)
        line = f'            {k:<31s} {v};\n' if v else f'            {k};\n'
        fv = fv.replace('            snes_lag_preconditioner         "-2";\n',
                        '            snes_lag_preconditioner         "-2";\n' + line, 1)
    elif a.startswith('sp:'):
        k, v = a[3:].split('=', 1)
        if re.search(rf'^        {k} .*;$', sp, re.M):
            sp = re.sub(rf'^        {k} .*;$', f'        {k} {v};', sp, flags=re.M)
        else:
            sp = sp.replace('        maxIter   2000;\n', f'        maxIter   2000;\n        {k} {v};\n', 1)
(M / new / 'fvSolution').write_text(fv)
(M / new / 'solidProperties').write_text(sp)
