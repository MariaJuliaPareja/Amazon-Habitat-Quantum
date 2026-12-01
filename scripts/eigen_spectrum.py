"""Lowest eigenstates and eigenvalues of the cost Hamiltonian, small and medium (2026-12-01).

The Hamiltonian is diagonal (only Z terms), so its eigenstates are the 2^n plans and its
eigenvalues are their H, the formula of src/config.py including the budget price MU c.x / B
(MU = smallest grid value whose minimum is within budget). Found by enumeration.

Output results/eigen_spectrum.csv: per size, the C.EIGEN_N_LOWEST lowest states and the
budget-constrained optimum (best plan within budget without the price).
  rank       number of states with a lower eigenvalue
  bits       leftmost bit = first free cell of cells.csv = qubit 0; 1 = protect
  eigenvalue H including the price;  H_no_price is H without it

The full spectrum is not written: the organisers' meta.json is kept out of the repository.

usage: python -I scripts/eigen_spectrum.py <conserv_parent> <data>
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import config as C  # noqa: E402


def spectrum(data, tier):
    import ch4_bfdcqo_bench as b
    import pandas as pd
    from conserv import Instance

    inst = Instance.load(f"{data}/amazon/{tier}")
    df = pd.read_csv(f"{data}/amazon/{tier}/cells.csv")
    free = df[df.status == "free"].reset_index(drop=True)
    assert np.allclose(inst.c, free.cost), "cell order differs from conserv"
    X = b.all_x(inst.N)
    e0 = b.energies(b.model(inst, 0.0), X)
    spent = X @ inst.c / inst.B
    feas = spent <= 1 + 1e-9
    mu = next(float(m) for m in C.geomspace(C.MU_GRID_SMALL_MEDIUM)
              if feas[np.argmin(e0 + m * spent)])
    # the bench model is H/2 - n_hab/2 (see src/config.py)
    n_hab = int(((inst.T - inst.A) > 0).sum())
    plain = 2 * e0 + n_hab
    h = plain + 2 * mu * spent
    order = np.argsort(h, kind="stable")
    h_sorted = h[order]
    opt = int(np.flatnonzero(feas)[np.argmin(e0[feas])])
    keys = [int(k) for k in order[: C.EIGEN_N_LOWEST]]
    if opt not in keys:
        keys.append(opt)
    rows = [dict(size=tier, MU=round(2 * mu, 6),
                 rank=int(np.searchsorted(h_sorted, h[k] - 1e-12)),
                 eigenvalue=round(float(h[k]), 6), H_no_price=round(float(plain[k]), 6),
                 bits="".join(map(str, X[k])),
                 cell_ids=";".join(map(str, free.cell_id[X[k] == 1])),
                 budget_used=round(float(spent[k]), 4), within_budget=bool(feas[k]),
                 is_optimum=k == opt) for k in keys]
    print(f"{tier}: {h.size} eigenvalues, ground {h_sorted[0]:.5f}, gap "
          f"{h_sorted[1] - h_sorted[0]:.3g}, highest {h_sorted[-1]:.4g}, optimum "
          f"{h[opt]:.5f} at rank {rows[-1]['rank'] if keys[-1] == opt else keys.index(opt)}",
          flush=True)
    return rows


def main():
    conserv, data = sys.argv[1], sys.argv[2]
    sys.argv = [sys.argv[0], conserv, data, "unused"]  # the bench module reads sys.argv[1]
    sys.path.insert(0, conserv)
    rows = [r for tier in ("small", "medium") for r in spectrum(data, tier)]
    with open(ROOT / "results/eigen_spectrum.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
