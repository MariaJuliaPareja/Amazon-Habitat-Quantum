"""When could the quantum strategy gain on classical? Size and budget-tightness sweep (2026-12-01).

Instances are cut from medium: the first n cells of a connected order (olp_backends.connected),
n = 12, 14, 16, 18, 20, all other cells fixed at 0 (olp_backends.restrict), budget
B_n = f * B * (cost of the n cells / cost of all 20 cells), f = 0.5, 0.75, 1.0, 1.25 (f < 1 is a
tighter budget). Same model and Lagrangian QUBO as scripts/quantum_compare.py (mu = smallest grid
value whose penalty minimum is within budget). Exact optimum by enumeration.

Per shot: BF-DCQO (toolkit, Ket, 10 x 1000, pooled exact states, seeds 0-2) and Ket SA
(ket.qulib.simulated_annealing, price, tuned temperatures, 100 sweeps, 28 runs). Classical SA is
a placeholder (added by the team later). Output results/when_quantum.csv.

usage: python -I scripts/when_quantum.py <conserv_parent> <data> [sizes...]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402

FRACS = C.SWEEP_BUDGET_FRACS


def main():
    conserv, data = sys.argv[1:3]
    sizes = [int(v) for v in sys.argv[3:]] or list(C.SWEEP_SIZES)
    sys.argv = [sys.argv[0], conserv, data, "unused"]
    sys.path.insert(0, conserv)
    import ch4_bfdcqo_bench as b
    from conserv import Instance
    from ket_sa import KetIsing, all_x, append, lagrange, qubo_energy, run_many, schedule
    from olp_backends import connected, restrict
    from qhack.ket_backend import bf_dcqo_state, run_bf_dcqo
    from qhack.qubo import QUBO

    inst = Instance.load(f"{data}/amazon/medium")
    q_full = b.model(inst, 0.0)
    out = ROOT / "results/when_quantum.csv"
    for n in sizes:
        keep = connected(inst, n)
        q0 = restrict(q_full, keep)
        a = np.zeros(n)
        W = np.zeros((n, n))
        for i, v in q0.linear.items():
            a[i] += v
        for (i, j), v in q0.quadratic.items():
            W[min(i, j), max(i, j)] += v
        c = inst.c[keep]
        X = all_x(n)
        e0 = qubo_energy(a, W, 0.0, X)
        for f in FRACS:
            B = f * inst.B * c.sum() / inst.c.sum()
            feas = X @ c <= B + 1e-9
            kstar = int(np.flatnonzero(feas)[np.argmin(e0[feas])])
            opt = float(e0[kstar])
            near = feas & (e0 <= opt + C.NEAR_TOL * abs(opt))
            mus = C.geomspace(C.MU_GRID_SMALL_MEDIUM)
            mu = next((float(m) for m in mus if feas[np.argmin(e0 + m * (X @ c) / B)]),
                      float(mus[-1]))
            gap = not any(int(np.argmin(e0 + m * (X @ c) / B)) == kstar for m in mus)
            base = dict(n=n, budget_frac=f, n_feasible=int(feas.sum()),
                        frac_feasible=round(float(feas.mean()), 5), k_opt=int(X[kstar].sum()),
                        duality_gap=gap, mu=round(mu, 4))
            a2, W2, c2 = lagrange(a, W, c, B, mu)
            # BF-DCQO on the same priced QUBO
            q = QUBO(n)
            for i in range(n):
                q.add_linear(i, float(a2[i]))
                for j in range(i + 1, n):
                    if W2[i, j] != 0:
                        q.add_quadratic(i, j, float(W2[i, j]))
            for seed in C.SEEDS:
                t = time.perf_counter()
                r = run_bf_dcqo(q, n_iter=C.BF_TOOLKIT["n_iter"], shots=C.BF_TOOLKIT["shots"],
                                seed=seed)
                p = np.mean([np.abs(bf_dcqo_state(q, hb)) ** 2 for hb in r.biases], axis=0)
                append(out, dict(**base, solver="BF-DCQO", seed=seed, p_opt=float(p[kstar]),
                                 p_near=float(p[near].sum()), p_feas=float(p[feas].sum()),
                                 seconds=round(time.perf_counter() - t, 1)))
            # Ket SA (price, tuned, 100 sweeps)
            t = time.perf_counter()
            sched = schedule(a2, W2, n, C.KET_SA["schedule"], C.KET_SA["sweeps"], (a, W))
            res = run_many(KetIsing(a2, W2, c2), n, sched, C.SWEEP_KET_SA_RUNS,
                           C.KET_SA["workers"], 0)
            keys = np.array([s for s, _, _ in res])
            append(out, dict(**base, solver="Ket SA", seed=0, p_opt=float(np.mean(keys == kstar)),
                             p_near=float(np.mean(near[keys])), p_feas=float(np.mean(feas[keys])),
                             seconds=round(time.perf_counter() - t, 1)))


if __name__ == "__main__":
    main()
