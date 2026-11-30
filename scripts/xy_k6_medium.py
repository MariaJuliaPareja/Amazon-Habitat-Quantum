"""XY-QAOA at the optimum's cell count (k = 6) on medium; completes quantum_compare.py, whose
XY rows used k = 3, 4, 5 and so could not contain the medium optimum (k = 6).
Same model, mu rule, shots and optimiser budget as quantum_compare.py.

usage: python -I xy_k6_medium.py <scripts_dir> <conserv_parent> <data> <seed> <out_csv>
"""

import csv
import sys

import numpy as np

scripts, conserv, data, seed, out = sys.argv[1:6]
seed = int(seed)
sys.argv = [sys.argv[0], conserv, data, "unused"]
sys.path.insert(0, scripts)
sys.path.insert(0, conserv)
import ch4_bfdcqo_bench as b  # noqa: E402
from conserv import Instance  # noqa: E402
from qhack.ket_backend import run_xy_qaoa  # noqa: E402

K, SHOTS, MAXITER = 6, 200_000, 120
inst = Instance.load(f"{data}/amazon/medium")
n = inst.N
X = b.all_x(n)
feas = X @ inst.c <= inst.B + 1e-9
q0 = b.model(inst, 0.0)
e0 = b.energies(q0, X)
kstar = int(np.flatnonzero(feas)[np.argmin(e0[feas])])
opt = float(e0[kstar])
near = feas & (e0 <= opt + 0.01 * abs(opt))
mu = next(float(m) for m in np.geomspace(0.01, 100, 41)
          if feas[np.argmin(b.energies(b.model(inst, m), X))])
q = b.model(inst, mu)
E = len(q.to_ising().J)
shell = X.sum(1) == K
rows = []
for qubo, label in ((q0, "no penalty"), (q, "penalty")):
    r = run_xy_qaoa(qubo, [list(range(n))], p=2, shots=SHOTS, maxiter=MAXITER, seed=seed,
                    hamming=[K])
    p = np.zeros(2**n)
    for k, c in r.counts.items():
        p[k] += c
    p /= p.sum()
    rows.append(dict(tier="medium", seed=seed, solver=f"XY-QAOA p=2, {label} k={K}",
                     p_opt=float(p[kstar]), p_near=float(p[near].sum()),
                     p_feas=float(p[feas].sum()), circuit_evals=r.n_evals,
                     cnot_per_circuit=2 * E * 2 + 8 * n))
    print(rows[-1], flush=True)
u = shell / shell.sum()
rows.append(dict(tier="medium", seed=seed, solver=f"uniform random at k={K}",
                 p_opt=float(u[kstar]), p_near=float(u[near].sum()), p_feas=float(u[feas].sum()),
                 circuit_evals=0, cnot_per_circuit=0))
print(rows[-1], flush=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
