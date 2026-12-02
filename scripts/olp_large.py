"""Large instance (200 cells): Fog of War with the toolkit's BF-DCQO as chunk solver, on Ket, QLM
(myQLM on the OLP) or Qiskit. Same loop, chunks, budget cap and objective as
scripts/large_benchmark.py; only the chunk solver differs from src/bf_dcqo.py:
  - circuit and loop: qhack.bfdcqo (trotter_terms + bf_loop, CVaR bias update, signed last step),
    6 iterations x 4000 shots per chunk, cold start (h_b = 0), seed = run * 1000 + chunk index;
  - budget: the chunk QUBO carries the unbalanced penalty of src/bf_dcqo.py (budget_penalty,
    l1 = 0.9, l2 = 0.1 of the objective scale); the chunk keeps the best FEASIBLE sample by the true
    objective, or its current plan if no sample beats it.
One CSV row per run in results/olp_large.csv.

usage: python -I scripts/olp_large.py <ket|qlm|qiskit> <runs, e.g. 0:2>
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from large_benchmark import describe  # noqa: E402
from olp_backends import BACKENDS, append  # noqa: E402
from qhack import bfdcqo as _bf  # noqa: E402
from qhack.qubo import QUBO  # noqa: E402
from qhack.qubo.model import bits_from_int  # noqa: E402

import config as C  # noqa: E402
import fog_of_war_demo as F  # noqa: E402
from bf_dcqo import budget_penalty, chunk_problem  # noqa: E402
from prepare_data import load_cells  # noqa: E402

N_ITER, SHOTS = C.BF_TOOLKIT_FOW["n_iter"], C.BF_TOOLKIT_FOW["shots"]
TK = C.BF_TOOLKIT


def chunk_qubo(S, lin, cost, B):
    """x^T S x + lin.x + unbalanced budget penalty, as a toolkit QUBO (x_i^2 = x_i)."""
    S = (S + S.T) / 2
    obj_scale = max(np.abs(S).max(), np.abs(lin).max(), 1e-12)
    pen = C.BF_PROJECT_PENALTY
    Sp, lp = budget_penalty(cost, B, pen["l1"] * obj_scale, pen["l2"] * obj_scale,
                            max(cost.mean(), 1e-12))
    M, v = S + Sp, lin + lp
    k = len(lin)
    q = QUBO(k)
    for i in range(k):
        q.add_linear(i, float(M[i, i] + v[i]))
        for j in range(i + 1, k):
            if M[i, j] != 0:
                q.add_quadratic(i, j, float(2 * M[i, j]))
    return q


def make_solver(fw, backend, run):
    state = BACKENDS[backend]
    calls = iter(range(10**6))

    def solve(chunk):
        S, lin, cost, B, x0 = chunk_problem(fw, chunk)
        S = (S + S.T) / 2
        q = chunk_qubo(S, lin, cost, B)
        k = q.n

        def sample(hb, rng):
            p = np.abs(state(q, hb)) ** 2
            draws = rng.choice(2**k, size=SHOTS, p=p / p.sum())
            ks, cs = np.unique(draws, return_counts=True)
            return {int(a): int(c) for a, c in zip(ks, cs, strict=True)}

        r = _bf.bf_loop(q, sample, N_ITER, TK["cvar_alpha"], TK["kappa"], TK["signed_final"],
                        run * 1000 + next(calls), None)
        best_x = np.asarray(x0, bool)
        best_E = float(best_x @ S @ best_x + lin @ best_x) if cost @ best_x <= B + 1e-6 else np.inf
        for key in {key for c in r.all_counts for key in c}:
            x = np.asarray(bits_from_int(int(key), k), bool)
            if cost @ x <= B + 1e-6:
                e = float(x @ S @ x + lin @ x)
                if e < best_E - 1e-12:
                    best_E, best_x = e, x
        new = fw.x.copy()
        new[np.array(chunk)] = best_x
        return new

    return solve


def main():
    backend, spec = sys.argv[1], sys.argv[2]
    a, b = (int(v) for v in spec.split(":"))
    df = load_cells(ROOT / "data/amazon/large/cells.csv")
    meta = json.loads((ROOT / "data/amazon/large/meta.json").read_text())
    for run in range(a, b):
        fw = F.FogOfWar(df, meta)
        fw.solve_chunk = make_solver(fw, backend, run)
        t = time.perf_counter()
        energies = [fw.energy()]
        F.explore(fw, energies)
        append(ROOT / "results/olp_large.csv",
               dict(solver=f"BF-DCQO toolkit [{backend}]", run=run, chunks=len(energies) - 1,
                    seconds=round(time.perf_counter() - t, 1), **describe(fw, fw.x.copy())))


if __name__ == "__main__":
    main()
