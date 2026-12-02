"""Scratch benchmark model (scripts/ch4_bfdcqo_bench.py, mu = 0) vs the project objective
(data/processed/<tier>/problem.npz). Enumerates every plan; maps qubits by cell id.
Run from the toolkit venv after src/prepare_data.py has built problem.npz.
usage: python -I objective_match.py <project_dir> <old_scripts> <conserv_parent> <data>"""
import sys

import numpy as np

proj, old_scripts, conserv, data = sys.argv[1:5]
sys.argv = [sys.argv[0], conserv, data, "unused"]
sys.path.insert(0, old_scripts)
sys.path.insert(0, conserv)
import ch4_bfdcqo_bench as b  # noqa: E402
from conserv import Instance  # noqa: E402

for tier in ("small", "medium"):
    z = np.load(f"{proj}/data/processed/{tier}/problem.npz")
    inst = Instance.load(f"{data}/amazon/{tier}")
    n = inst.N
    pos = {int(c): i for i, c in enumerate(z["cells"])}
    perm = np.array([pos[int(c)] for c in inst.free_ids])  # bench qubit i -> project index
    X = b.all_x(n).astype(float)
    Xp = X[:, np.argsort(perm)]  # same plans, project ordering
    Ep = np.einsum("ki,ij,kj->k", Xp, z["Q"], Xp, optimize=True) + float(z["offset"])
    Eb = b.energies(b.model(inst, 0.0), X)
    feas = X @ inst.c <= inst.B + 1e-9
    slope, icpt = np.polyfit(Ep, Eb, 1)
    resid = np.abs(Eb - (slope * Ep + icpt)).max()
    kb = int(np.flatnonzero(feas)[np.argmin(Eb[feas])])
    kp = int(np.flatnonzero(feas)[np.argmin(Ep[feas])])
    rank = int((Ep[feas] < Ep[kb]).sum())
    print(f"{tier}: beta/gamma in npz {float(z['beta'])}/{float(z['gamma'])}; "
          f"Eb = {slope:.4f} Ep + {icpt:.4f}, max residual {resid:.2e}; "
          f"same constrained optimum: {kb == kp} (bench optimum ranks {rank} under project)")
    print(f"   bench optimum cells {sorted(int(inst.free_ids[i]) for i in np.flatnonzero(X[kb]))}")
    print(f"   project optimum cells {sorted(int(inst.free_ids[i]) for i in np.flatnonzero(X[kp]))}"
          f", E_project {Ep[kp]:.4f}, cost/B {X[kp] @ inst.c / inst.B:.4f}")
