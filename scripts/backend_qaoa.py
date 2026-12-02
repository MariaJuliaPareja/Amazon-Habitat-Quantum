"""The repo's CVaR-QAOA (p = 3, alpha 0.1) on two simulators: Ket and Qiskit Aer.

Same QUBO, priced budget and per-shot metrics as scripts/quantum_compare.py (small and medium,
seed 0, maxiter 120, 200,000 final shots). Records wall time, p_opt, p_feas and the total
variation distance between the two final distributions.
Output: results/final/backend_qaoa.csv

usage: python -I scripts/backend_qaoa.py <conserv_parent> <data_dir> [small,medium]
Rows of tiers not given are kept from the existing CSV. Run with nothing else on the machine:
the times are wall-clock.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
conserv, data = sys.argv[1:3]
TIERS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["small", "medium"]
sys.argv = [sys.argv[0], conserv, data, "unused"]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, conserv)
import ch4_bfdcqo_bench as b  # noqa: E402
from conserv import Instance  # noqa: E402
from qhack.ket_backend import run_qaoa as ket_qaoa  # noqa: E402
from qhack.qiskit_backend import run_qaoa as qiskit_qaoa  # noqa: E402

import config as C  # noqa: E402

OUT = ROOT / "results/final/backend_qaoa.csv"
kept = []
if OUT.exists():
    with open(OUT) as f:
        kept = [r for r in csv.DictReader(f) if r["tier"] not in TIERS]
rows = []
for tier in TIERS:
    inst = Instance.load(f"{data}/amazon/{tier}")
    n = inst.N
    X = b.all_x(n)
    feas = X @ inst.c <= inst.B + 1e-9
    e0 = b.energies(b.model(inst, 0.0), X)
    kstar = int(np.flatnonzero(feas)[np.argmin(e0[feas])])
    mu = next(float(m) for m in C.geomspace(C.MU_GRID_SMALL_MEDIUM)
              if feas[np.argmin(b.energies(b.model(inst, m), X))])
    q = b.model(inst, mu)
    probs = {}
    for name, fn in (("ket", ket_qaoa), ("qiskit", qiskit_qaoa)):
        t = time.perf_counter()
        r = fn(q, p=C.QAOA_FINAL["p"], shots=C.OTHER_QUANTUM["shots_final"],
               maxiter=C.OTHER_QUANTUM["maxiter"], seed=0, cvar_alpha=C.QAOA_FINAL["cvar_alpha"])
        secs = time.perf_counter() - t
        p = np.zeros(2**n)
        for k, c in r.counts.items():
            p[int(k)] += c
        p /= p.sum()
        probs[name] = p
        rows.append(dict(tier=tier, n=n, backend=name, method="QAOA (CVaR, p=3)", seed=0,
                         circuit_evals=r.n_evals, seconds=round(secs, 1),
                         p_opt=float(p[kstar]), p_feas=float(p[feas].sum()), tvd_vs_ket=None))
        print(rows[-1], flush=True)
    rows[-1]["tvd_vs_ket"] = round(0.5 * float(np.abs(probs["ket"] - probs["qiskit"]).sum()), 5)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(kept + rows)
