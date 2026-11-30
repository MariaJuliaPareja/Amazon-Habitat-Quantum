"""Does a higher-order budget penalty close the Lagrangian duality gap? (scratch, enumeration)

Encoding E_p(x) = E0(x) + mu * (cost(x) / B)^p. p = 1 is the current Lagrangian QUBO, p = 2 is still
a QUBO, p >= 3 is a HUBO (terms up to degree p after x^2 = x). For each p: mu_feas = smallest mu on
a grid whose unconstrained optimum is feasible (the rule used so far), and mu_best = the grid mu
whose optimum has the best true objective (an oracle, shows the best any mu can do).
Reports: is the encoding's optimum the constrained optimum, rank of the constrained optimum, gap.
"""

import sys
from math import comb

import numpy as np

old_scripts, conserv, data = sys.argv[1:4]
sys.argv = [sys.argv[0], conserv, data, "unused"]
sys.path.insert(0, old_scripts)
sys.path.insert(0, conserv)
import ch4_bfdcqo_bench as b  # noqa: E402
from conserv import Instance  # noqa: E402

for tier in ("small", "medium"):
    inst = Instance.load(f"{data}/amazon/{tier}")
    n = inst.N
    X = b.all_x(n)
    cost = X @ inst.c / inst.B
    feas = cost <= 1 + 1e-9
    e0 = b.energies(b.model(inst, 0.0), X)
    kstar = int(np.flatnonzero(feas)[np.argmin(e0[feas])])
    opt = e0[kstar]
    print(f"\n{tier}: n={n}, optimum E0* = {opt:.4f}, its cost/B = {cost[kstar]:.3f}")
    print("  p  terms(deg<=p)  mu_feas  opt==enc  rank  gap      | mu_best  opt==enc  gap")
    grid = np.geomspace(0.001, 1000, 121)
    for p in (1, 2, 3, 4, 6, 8):
        terms = sum(comb(n, d) for d in range(1, min(p, n) + 1))
        res = []
        for mu in grid:
            e = e0 + mu * cost**p
            k = int(np.argmin(e))
            res.append((mu, k, e))
        f = next(r for r in res if feas[r[1]])
        best = min((r for r in res if feas[r[1]]), key=lambda r: e0[r[1]])

        def show(r):
            mu, k, e = r
            rank = int((e < e[kstar]).sum())
            return mu, k == kstar, rank, (e0[k] - opt) / abs(opt)

        mf, okf, rf, gf = show(f)
        mb, okb, rb, gb = show(best)
        print(f"  {p}  {terms:>11}  {mf:8.3g}  {okf!s:>8}  {rf:>4}  {gf:.4f}   | {mb:7.3g}  "
              f"{okb!s:>8}  {gb:.4f}")
