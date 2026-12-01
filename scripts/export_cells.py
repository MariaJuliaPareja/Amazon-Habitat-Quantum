"""Write the cells each method selects, for small, medium and large (2026-12-01).

Outputs:
  results/selected_cells.csv  one row per (size, method, selected cell_id)
  results/selected_plans.csv  one row per (size, method): H, budget used, number of cells, ids

Methods (settings from src/config.py, seed 0):
  small, medium: exact constrained optimum (enumeration); Ket SA and toolkit BF-DCQO, each as its
                 best sample within budget (56 runs, 10 x 1000 shots).
  large:         Fog of War with exact chunks, with Ket SA chunks, with project BF-DCQO chunks.
H is the formula of src/config.py (lower is better), with that size's weights.
Project BF-DCQO is not reproducible: Ket's sampler ignores the seed.

usage: python -I scripts/export_cells.py <conserv_parent> <data>
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import ket_sa as KS  # noqa: E402

import config as C  # noqa: E402

PLANS: list[dict] = []


def record(size, method, ids, H, budget_used):
    """Add one plan and rewrite both files, so a long run keeps what is already done."""
    ids = sorted(int(i) for i in ids)
    PLANS.append(dict(size=size, method=method, H=round(float(H), 5),
                      budget_used=round(float(budget_used), 4), n_cells=len(ids),
                      cell_ids=";".join(map(str, ids))))
    print(PLANS[-1], flush=True)
    with open(ROOT / "results/selected_plans.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(PLANS[0]))
        w.writeheader()
        w.writerows(PLANS)
    with open(ROOT / "results/selected_cells.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["size", "method", "cell_id"])
        for p in PLANS:
            w.writerows([p["size"], p["method"], i] for i in p["cell_ids"].split(";"))


def small_medium(conserv, data, tier):
    import pandas as pd

    sys.argv = [sys.argv[0], conserv, data, "unused"]
    sys.path.insert(0, conserv)
    import ch4_bfdcqo_bench as b
    from conserv import Instance
    from qhack.ket_backend import run_bf_dcqo

    inst = Instance.load(f"{data}/amazon/{tier}")
    df = pd.read_csv(f"{data}/amazon/{tier}/cells.csv")
    free = df[df.status == "free"].reset_index(drop=True)
    assert np.allclose(inst.c, free.cost), "cell order differs from conserv"
    n = inst.N
    X = KS.all_x(n)
    q0 = b.model(inst, 0.0)
    e0 = b.energies(q0, X)
    feas = X @ inst.c <= inst.B + 1e-9
    n_hab = int(((inst.T - inst.A) > 0).sum())

    def add(method, keys):
        keys = np.unique(np.asarray(list(keys), dtype=np.int64))
        keys = keys[feas[keys]]
        if not keys.size:
            print(f"{tier} {method}: no sample within budget", flush=True)
            return
        k = int(keys[np.argmin(e0[keys])])
        # the bench model is H/2 - n_hab/2 (see src/config.py)
        record(tier, method, free.cell_id[X[k] == 1], 2 * e0[k] + n_hab,
               X[k] @ inst.c / inst.B)

    add("exact optimum", np.flatnonzero(feas))

    mu = next(float(m) for m in C.geomspace(C.MU_GRID_SMALL_MEDIUM)
              if feas[np.argmin(e0 + m * (X @ inst.c) / inst.B)])
    a = np.zeros(n)
    W = np.zeros((n, n))
    for i, v in q0.linear.items():
        a[i] += v
    for (i, j), v in q0.quadratic.items():
        W[min(i, j), max(i, j)] += v
    a2, W2, c2 = KS.lagrange(a, W, inst.c, inst.B, mu)
    K = C.KET_SA
    sched = KS.schedule(a2, W2, n, K["schedule"], K["sweeps"], (a, W))
    res = KS.run_many(KS.KetIsing(a2, W2, c2), n, sched, K["runs"], K["workers"], 0)
    add(f"Ket SA, best of {K['runs']} runs", (s for s, _, _ in res))

    tk = C.BF_TOOLKIT
    r = run_bf_dcqo(b.model(inst, mu), n_iter=tk["n_iter"], shots=tk["shots"], seed=0)
    add(f"BF-DCQO toolkit, best of {tk['n_iter'] * tk['shots']} shots",
        (k for c in r.all_counts for k in c))


def record_fw(method, fw, x):
    ids = [fw.free[i] for i in np.flatnonzero(x)]
    record("large", method, ids, fw.energy(x), fw.cost @ x / fw.B)


def large():
    import large_benchmark as LB

    from bf_dcqo import solve_chunk_bfdcqo

    _F, fw = KS._fw()
    _F.explore(fw, [fw.energy()])
    record_fw("Fog of War, exact chunks", fw, fw.x.copy())

    # ket_sa.fow keeps its plan local: capture it through describe() and do not append to its CSV
    describe, append, last = LB.describe, KS.append, {}
    LB.describe = lambda fw, x: last.update(fw=fw, x=x) or describe(fw, x)
    KS.append = lambda *_: None
    K = C.KET_SA
    KS.fow("0:1", K["workers"], K["encoding"], K["sweeps"], K["runs_per_chunk"])
    LB.describe, KS.append = describe, append
    record_fw("Fog of War, Ket SA chunks", last["fw"], last["x"])

    _F, fw = KS._fw()
    calls = iter(range(10**6))
    fw.solve_chunk = lambda ch: solve_chunk_bfdcqo(fw, ch, seed=next(calls), **C.BF_PROJECT)
    _F.explore(fw, [fw.energy()])
    record_fw("Fog of War, BF-DCQO project chunks", fw, fw.x.copy())


if __name__ == "__main__":
    conserv_dir, data_dir = sys.argv[1], sys.argv[2]
    for tier in ("small", "medium"):
        small_medium(conserv_dir, data_dir, tier)
    large()
