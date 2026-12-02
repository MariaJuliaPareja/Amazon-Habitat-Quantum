"""Where the QAOA time goes: one CVaR-QAOA evaluation (p = 3) on each simulator path.

Until 2 Dec 2026 qhack's Qiskit run_qaoa trained with qiskit.quantum_info.Statevector (Qiskit's
reference simulator); since toolkit commit 37b995e (D-19) it trains with Aer's statevector method.
Both sample the final circuit with Qiskit Aer; qhack's Ket run_qaoa uses Ket's simulator for both.
This times one state (one training evaluation) at 12 and 20 qubits on Ket,
quantum_info.Statevector and Qiskit Aer's statevector method, checks the states agree, and times
the final 200,000-shot sampling on Ket and Aer. Same QUBO and priced budget as
scripts/backend_qaoa.py; random angles (seed 0). Run with nothing else on the machine.
Output: results/final/backend_qaoa_eval.csv

usage: python -I scripts/backend_qaoa_eval.py <conserv_parent> <data_dir>
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
conserv, data = sys.argv[1:3]
sys.argv = [sys.argv[0], conserv, data, "unused"]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, conserv)
import ch4_bfdcqo_bench as b  # noqa: E402
from conserv import Instance  # noqa: E402
from qhack.ket_backend.core import _qaoa_circuit, _sample_counts  # noqa: E402
from qhack.ket_backend.core import qaoa_state as ket_state  # noqa: E402
from qhack.qiskit_backend import _bind, _reorder, sample_counts  # noqa: E402
from qhack.qiskit_backend import qaoa_state as qk_state  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402

import config as C  # noqa: E402

P = 3
REPS = {"small": 20, "medium": 5}


def tier_rows(tier: str) -> list[dict]:
    inst = Instance.load(f"{data}/amazon/{tier}")
    n = inst.N
    X = b.all_x(n)
    feas = X @ inst.c <= inst.B + 1e-9
    mu = next(float(m) for m in C.geomspace(C.MU_GRID_SMALL_MEDIUM)
              if feas[np.argmin(b.energies(b.model(inst, m), X))])
    ising = b.model(inst, mu).to_ising()
    rng = np.random.default_rng(0)
    g, be = rng.uniform(0, 1, P), rng.uniform(0, 1, P)
    aer = AerSimulator(method="statevector")

    def aer_state():
        qc = _bind(ising, g, be)
        qc.save_statevector()
        return _reorder(np.asarray(aer.run(qc).result().get_statevector()), n)

    fns = {"ket": lambda: ket_state(ising, g, be),
           "qiskit quantum_info.Statevector (toolkit before 2 Dec)": lambda: qk_state(ising, g, be),
           "qiskit Aer statevector (toolkit since 2 Dec)": aer_state}
    rows, ref = [], None
    for name, fn in fns.items():
        fn()  # warm-up
        ts = []
        for _ in range(REPS[tier]):
            t = time.perf_counter()
            psi = fn()
            ts.append(time.perf_counter() - t)
        psi = psi / np.linalg.norm(psi)  # Ket's state had norm^2 = 1 - 1.2e-6 here
        ref = psi if ref is None else ref
        rows.append(dict(tier=tier, n=n, what="one state (one training evaluation)",
                         backend=name, seconds_median=round(float(np.median(ts)), 4),
                         reps=len(ts), fidelity_vs_ket=round(float(abs(np.vdot(ref, psi)) ** 2),
                                                             9)))
        print(rows[-1], flush=True)
    shots = C.OTHER_QUANTUM["shots_final"]
    samplers = {"ket": lambda: _sample_counts(n, lambda q: _qaoa_circuit(ising, q, g, be),
                                              shots, 0),
                "qiskit Aer (used for final sampling)":
                    lambda: sample_counts(_bind(ising, g, be), shots, 0)}
    for name, fn in samplers.items():
        t = time.perf_counter()
        fn()
        rows.append(dict(tier=tier, n=n, what=f"final sampling, {shots} shots", backend=name,
                         seconds_median=round(time.perf_counter() - t, 3), reps=1,
                         fidelity_vs_ket=None))
        print(rows[-1], flush=True)
    return rows


rows = tier_rows("small") + tier_rows("medium")
out = ROOT / "results/final/backend_qaoa_eval.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("written", out)
