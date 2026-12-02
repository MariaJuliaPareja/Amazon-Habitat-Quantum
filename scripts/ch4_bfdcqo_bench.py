"""Ch4 small/medium benchmark: BF-DCQO vs classical nulls and baselines (scratch, not committed).

Model (C4-1 A, C4-3 A, D4 C; weights ASSUMED, shape-only): minimise
  E0(x) = -sum_h (u_h - u_h^2 / 2) - beta sum_edges x_i x_j - gamma sum_i p_i x_i,
  u_h = sum_i a_ih x_i / R_h, R_h = T_h - A_h (habitats with R_h > 0),
subject to cost(x) <= B. Solvers see the Lagrangian QUBO E0 + mu * cost(x) / B; mu is the smallest
value on a grid whose unconstrained QUBO optimum is feasible (found by enumeration, same QUBO for
all solvers). Score: best *feasible* E0 among a solver's samples; exact constrained optimum by
enumeration.
Equal sample budget for the samplers: 10 iterations x 1000 shots = 10,000 samples.

usage: python -I ch4_bfdcqo_bench.py <conserv_parent_dir> <data_dir> <out_csv>
"""

from __future__ import annotations

import csv
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
from conserv import Instance
from qhack import bfdcqo as B
from qhack.classical import simulated_annealing
from qhack.ket_backend import run_bf_dcqo, run_digitized_annealing
from qhack.qubo import QUBO
from qhack.qubo.model import bits_from_int

import config as C

# This model is H/2 - (number of habitats)/2 (see src/config.py), so it uses half the weights.
# BETA and GAMMA of the Hamiltonian are equal for small and medium (asserted below).
assert C.HAMILTONIAN["small"] == C.HAMILTONIAN["medium"], "small/medium weights differ"
assert not C.HAMILTONIAN["small"]["clip_area"], "this model does not clip a_ih"
BETA, GAMMA = C.HAMILTONIAN["small"]["beta"] / 2, C.HAMILTONIAN["small"]["gamma"] / 2
SEEDS = range(5)
SHOTS, N_ITER = C.BF_TOOLKIT["shots"], C.BF_TOOLKIT["n_iter"]


def model(inst, mu):
    R = inst.T - inst.A
    keep = R > 0
    a = inst.a[:, keep] / R[keep]  # (N, H') normalised hectares
    n = inst.N
    lin = -a.sum(1) + 0.5 * (a**2).sum(1) - GAMMA * inst.p + mu * inst.c / inst.B
    W = a @ a.T  # u^2/2 cross terms: sum_h a_ih a_jh for i < j
    np.fill_diagonal(W, 0.0)
    for i, j in inst.edges:
        W[i, j] -= BETA
        W[j, i] -= BETA
    q = QUBO(n)
    for i in range(n):
        q.add_linear(i, float(lin[i]))
        for j in range(i + 1, n):
            if W[i, j] != 0:
                q.add_quadratic(i, j, float(W[i, j]))
    return q


def all_x(n):
    ks = np.arange(2**n, dtype=np.int64)
    return ((ks[:, None] >> (n - 1 - np.arange(n))) & 1).astype(np.int8)


def near_mask(inst, e0, feas):
    """Within budget and H within C.NEAR_TOL (1 %) of the best H within budget.

    e0 are this model's energies, (H - n_habitats)/2; the tolerance is taken on H itself,
    the formula of src/config.py, as for the large chunks (fixed 2026-12-01).
    """
    H = 2.0 * e0 + int(((inst.T - inst.A) > 0).sum())
    opt = H[feas].min()
    return feas & (H - opt <= C.NEAR_TOL * abs(opt))


def energies(q, X):
    a = np.zeros(q.n)
    W = np.zeros((q.n, q.n))
    for i, v in q.linear.items():
        a[i] += v
    for (i, j), v in q.quadratic.items():
        W[i, j] += v
    return q.offset + X @ a + np.einsum("ki,ij,kj->k", X, W, X, optimize=True)


def main():
    rows = []
    for tier in ("small", "medium"):
        inst = Instance.load(f"{sys.argv[2]}/amazon/{tier}")
        n = inst.N
        X = all_x(n)
        feas = X @ inst.c <= inst.B + 1e-9
        q0 = model(inst, 0.0)
        e0 = energies(q0, X)
        opt = float(e0[feas].min())
        mu = None
        for m in C.geomspace(C.MU_GRID_SMALL_MEDIUM):
            if feas[np.argmin(energies(model(inst, m), X))]:
                mu = float(m)
                break
        q = model(inst, mu)
        print(f"{tier}: n={n} E0* = {opt:.4f} mu = {mu:.3g} feasible share {feas.mean():.3%}",
              flush=True)

        def score(keys, n=n, inst=inst, q0=q0):
            best = np.inf
            for k in keys:
                x = bits_from_int(int(k), n)
                if inst.feasible(x):
                    best = min(best, q0.energy(x))
            return best

        def add(solver, seed, best, secs, extra="", tier=tier, n=n, opt=opt):
            gap = (best - opt) / abs(opt) if np.isfinite(best) else np.nan
            rows.append(dict(tier=tier, n=n, solver=solver, seed=seed, best_feasible_E0=best,
                             optimum=opt, gap=gap, hit=bool(np.isclose(best, opt)),
                             seconds=round(secs, 2), extra=extra))
            print(f"  {solver:22s} seed {seed} gap {gap:.4f} hit {np.isclose(best, opt)} "
                  f"{secs:.1f}s {extra}", flush=True)

        for seed in SEEDS:
            t = time.perf_counter()
            x, _ = simulated_annealing(q, seed=seed)
            add("SA (qhack)", seed, score([int("".join(map(str, x)), 2)]),
                time.perf_counter() - t)
            rng = np.random.default_rng(seed)
            t = time.perf_counter()
            add("uniform random 10k", seed, score(rng.integers(0, 2**n, SHOTS * N_ITER)),
                time.perf_counter() - t)
            def feas_rank(x, q=q, inst=inst):  # D4: feasible samples ranked first
                return q.energy(x) + (0.0 if inst.feasible(x) else 1e3)

            for greedy, name in ((True, "BF-Tilted (ours)"), (False, "BF-Random")):
                t = time.perf_counter()
                r = B.run_bf_tilted(q, n_iter=N_ITER, shots=SHOTS, greedy=greedy, seed=seed)
                add(name, seed, score(k for c in r.all_counts for k in c),
                    time.perf_counter() - t)
            for ef, name in ((None, "BF-Null (S99 literal)"), (feas_rank, "BF-Null S99 +feas")):
                t = time.perf_counter()
                r = B.run_s99_null(q, n_iter=N_ITER, shots=SHOTS, seed=seed, energy_fn=ef)
                add(name, seed, score(k for c in r.all_counts for k in c),
                    time.perf_counter() - t)
            t = time.perf_counter()
            r = run_digitized_annealing(q, shots=SHOTS * N_ITER, seed=seed)
            add("digitized annealing", seed, score(r.counts), time.perf_counter() - t,
                "K=50 T=25")
            for ef, name in ((None, "BF-DCQO (Ket)"), (feas_rank, "BF-DCQO +feas")):
                t = time.perf_counter()
                r = run_bf_dcqo(q, n_iter=N_ITER, shots=SHOTS, seed=seed, energy_fn=ef)
                add(name, seed, score(k for c in r.all_counts for k in c),
                    time.perf_counter() - t)
    with open(sys.argv[3], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
