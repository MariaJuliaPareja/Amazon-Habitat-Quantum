"""Ket's own classical solver, ket.qulib.simulated_annealing, as a baseline on small, medium and
large (2026-12-01).

Ket's SA minimises a Ket Hamiltonian with single-bit flips and geometric cooling, and returns the
best state it saw. It is used here unchanged; two things around it are ours:
  1. Speed: the Hamiltonian is built in one go from its Ising terms (ket.expv.Hamiltonian over a
     list of Pauli terms). Adding terms one by one with `+` re-merges all terms each time
     (O(T^2)): 60 qubits took 4.3 s and 100 qubits 32 s per energy; built in one go, 0.1 s and
     0.05 s, and 0.3 s at 200 qubits. Same energies as numpy.
  2. The budget: Ket's SA has no constraints, so the budget must be in the Hamiltonian:
     - "lagrange": price mu * cost/B (the same QUBO the quantum methods use). Duality gap: its
       minimum is never the constrained optimum on our instances;
     - "slack": A (sum_i c_i x_i / B + sum_k w_k s_k - 1)^2, K slack bits, w_k = 2^k/(2^K - 1).
       With A large enough its minimum IS the constrained optimum (up to the slack resolution);
       A is set per instance as the smallest value on a grid for which that holds, checked by
       enumerating every plan.
  Temperatures: "default" = Ket's defaults (1000 -> 0.01, x0.99, 1146 steps, far above our energy
  scale ~1); "tuned" = T0 from the mean uphill single-flip energy change at random states
  (acceptance 0.8), Tf = T0 / 1000, and a chosen number of sweeps (steps = sweeps x qubits).

Each SA run returns one plan, so per-run (per-shot) metrics: p_opt, p_near, p_feas as elsewhere.

usage:
  python -I scripts/ket_sa.py tune  <conserv_parent> <data> <tier> <runs> <workers>
  python -I scripts/ket_sa.py chunks <runs> <workers> <encoding> <schedule> <sweeps>
  python -I scripts/ket_sa.py fow <runs a:b> <workers> <encoding> <sweeps> <sa_runs_per_chunk>
  python -I scripts/ket_sa.py whole <runs> <workers> <encoding> <sweeps>
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("KBW_PB", "false")
import config as C  # noqa: E402

K_SLACK = C.KET_SA["k_slack"]


# ---------------------------------------------------------------- the Ket Hamiltonian
class KetIsing:
    """Picklable Hamiltonian callable for ket.qulib: const + sum h_i Z_i + sum J_ij Z_i Z_j."""

    def __init__(self, a, W, const=0.0):
        """From the QUBO E(x) = const + a.x + sum_{i<j} W_ij x_i x_j (W upper triangular)."""
        a = np.asarray(a, float)
        W = np.triu(np.asarray(W, float), 1)
        Ws = W + W.T
        self.n = len(a)
        self.const = float(const + a.sum() / 2 + W.sum() / 4)
        self.h = (-a / 2 - Ws.sum(1) / 4).tolist()
        iu = np.argwhere(np.abs(W) > 1e-15)
        self.pairs = [(int(i), int(j), float(W[i, j] / 4)) for i, j in iu]

    def __call__(self, q):
        from ket import Z, obs
        from ket.expv import Hamiltonian, Pauli

        with obs():
            proc = q.ket_process
            ts = [Pauli(None, None, _process=proc, _map={}, _coef=self.const)]
            ts += [h * Z(q[i]) for i, h in enumerate(self.h) if h != 0.0]
            ts += [w * Z(q[i]) * Z(q[j]) for i, j, w in self.pairs]
            return Hamiltonian(ts, proc)


def qubo_energy(a, W, const, X):
    Xf = X.astype(float)
    return const + Xf @ a + np.einsum("ki,ij,kj->k", Xf, np.triu(W, 1), Xf, optimize=True)


def all_x(n):
    ks = np.arange(2**n, dtype=np.int64)
    return ((ks[:, None] >> (n - 1 - np.arange(n))) & 1).astype(np.int8)  # var 0 = MSB


# ---------------------------------------------------------------- budget encodings
def lagrange(a, W, cost, B, mu):
    return a + mu * cost / B, W, 0.0


def slack(a, W, cost, B, A, K=K_SLACK):
    """f(x) + A (sum c_i x_i / B + sum_k w_k s_k - 1)^2 over n + K variables (slack last)."""
    n = len(a)
    g = np.concatenate([cost / B, 2.0 ** np.arange(K) / (2**K - 1)])
    a2 = np.concatenate([a, np.zeros(K)]) + A * (g**2 - 2 * g)
    W2 = np.zeros((n + K, n + K))
    W2[:n, :n] = np.triu(W, 1)
    W2 += np.triu(2 * A * np.outer(g, g), 1)
    return a2, W2, float(A)


def slack_min_penalty(cost, B, X, K=K_SLACK):
    """min over slack of (c.x/B + s - 1)^2 for every plan x (rows of X)."""
    r = 1 - X @ (cost / B)
    d = 1.0 / (2**K - 1)
    near = np.clip(np.round(r / d), 0, 2**K - 1) * d
    return np.where(r < 0, r, r - near) ** 2


def exact_A(e0, pen, kstar, grid=None):
    """Smallest A on the grid with argmin(e0 + A pen) == kstar (None if none)."""
    grid = C.geomspace(C.KET_SA["slack_A_grid"]) if grid is None else grid
    return next((float(A) for A in grid if int(np.argmin(e0 + A * pen)) == kstar), None)


# ---------------------------------------------------------------- one SA run (worker)
def _run(args):
    ham, n_total, T0, Tf, rate, seed = args
    from ket.qulib import simulated_annealing

    random.seed(seed)
    t = time.perf_counter()
    state, e = simulated_annealing(ham, n_total, T0, Tf, rate, num_evaluations=1,
                                   multiprocessing=False)
    return int(state), float(e), time.perf_counter() - t


def _t_accept(a, W, seed=0, p=C.KET_SA["t_accept"]):
    """Temperature at which the mean uphill single-flip move is accepted with probability p."""
    rng = np.random.default_rng(seed)
    Ws = np.triu(W, 1) + np.triu(W, 1).T
    X = rng.integers(0, 2, (256, len(a))).astype(float)
    dE = (1 - 2 * X) * (a + X @ Ws)          # dE of flipping bit i: (1 - 2 x_i) * field_i
    up = dE[dE > 0]
    return float(-up.mean() / math.log(p)) if up.size else 1.0


def schedule(a, W, n_total, kind, sweeps, obj=None):
    """(T0, Tf, rate) for Ket's geometric cooling. T0 from the full Hamiltonian (penalty
    included); Tf = 1/1000 of the same scale for the objective alone (obj = (a, W)), so the run
    ends cold on the objective even when the penalty term is much larger."""
    if kind == "default":
        return 1000.0, 0.01, 0.99
    T0 = _t_accept(a, W)
    Tf = (_t_accept(*obj) if obj is not None else T0) / C.KET_SA["t_ratio"]
    steps = max(1, sweeps * n_total)
    return T0, Tf, float((Tf / T0) ** (1 / steps))


def run_many(ham, n_total, sched, runs, workers, seed0):
    args = [(ham, n_total, *sched, seed0 * 100_003 + r) for r in range(runs)]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_run, args))


def append(path, row):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print({k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


def evaluate(label, a_obj, W_obj, cost, B, e0, kstar, near, feas, enc, A_or_mu, sched_kind,
             sweeps, runs, workers, out, extra):
    n = len(a_obj)
    if enc == "lagrange":
        a2, W2, c2 = lagrange(a_obj, W_obj, cost, B, A_or_mu)
    else:
        a2, W2, c2 = slack(a_obj, W_obj, cost, B, A_or_mu)
    n_total = len(a2)
    ham = KetIsing(a2, W2, c2)
    sched = schedule(a2, W2, n_total, sched_kind, sweeps, (a_obj, W_obj))
    steps = round(math.log(sched[1] / sched[0]) / math.log(sched[2]))
    t = time.perf_counter()
    res = run_many(ham, n_total, sched, runs, workers, extra.get("seed", 0))
    keys = np.array([s >> (n_total - n) for s, _, _ in res])
    append(out, dict(**extra, solver=f"Ket SA [{enc}, {sched_kind}"
                     f"{'' if sched_kind == 'default' else f', {sweeps} sweeps'}]",
                     encoding=enc, A_or_mu=round(A_or_mu, 6), qubits=n_total, steps=steps,
                     T0=round(sched[0], 6), runs=runs, p_opt=float(np.mean(keys == kstar)),
                     p_near=float(np.mean(near[keys])), p_feas=float(np.mean(feas[keys])),
                     sec_per_run=round(float(np.mean([r[2] for r in res])), 2),
                     wall_seconds=round(time.perf_counter() - t, 1)))
    return keys


# ---------------------------------------------------------------- small / medium
def tune(conserv, data, tier, runs, workers):
    sys.argv = [sys.argv[0], conserv, data, "unused"]
    sys.path.insert(0, conserv)
    import ch4_bfdcqo_bench as b
    from conserv import Instance

    inst = Instance.load(f"{data}/amazon/{tier}")
    n = inst.N
    q0 = b.model(inst, 0.0)
    a = np.zeros(n)
    W = np.zeros((n, n))
    for i, v in q0.linear.items():
        a[i] += v
    for (i, j), v in q0.quadratic.items():
        W[min(i, j), max(i, j)] += v
    X = all_x(n)
    e0 = qubo_energy(a, W, 0.0, X)
    feas = X @ inst.c <= inst.B + 1e-9
    kstar = int(np.flatnonzero(feas)[np.argmin(e0[feas])])
    opt = float(e0[kstar])
    near = feas & (e0 <= opt + C.NEAR_TOL * abs(opt))
    mu = next(float(m) for m in C.geomspace(C.MU_GRID_SMALL_MEDIUM)
              if feas[np.argmin(e0 + m * (X @ inst.c) / inst.B)])
    A = exact_A(e0, slack_min_penalty(inst.c, inst.B, X), kstar)
    print(f"{tier}: n={n} mu={mu:.3g} exact slack A={A}", flush=True)
    # sanity: Ket energy == numpy energy for the slack encoding at random states
    from ket.qulib import energy

    a2, W2, c2 = slack(a, W, inst.c, inst.B, A)
    rng = np.random.default_rng(1)
    Y = rng.integers(0, 2, (3, len(a2)))
    ek = [energy(KetIsing(a2, W2, c2), [int(v) for v in y], len(a2)) for y in Y]
    assert np.allclose(ek, qubo_energy(a2, W2, c2, Y), atol=1e-8), (ek, qubo_energy(a2, W2, c2, Y))
    out = ROOT / f"results/ket_sa_{tier}.csv"
    grid = os.environ.get("KETSA_GRID", "lagrange:default:0,lagrange:tuned:20,"
                          "lagrange:tuned:100,slack:default:0,slack:tuned:100,slack:tuned:1000")
    for item in grid.split(","):
        enc, kind, sweeps = item.split(":")
        evaluate(tier, a, W, inst.c, inst.B, e0, kstar, near, feas, enc,
                 mu if enc == "lagrange" else A, kind, int(sweeps), runs, workers, out,
                 dict(tier=tier, chunk_row="", seed=0))


# ---------------------------------------------------------------- large chunks
def chunk_problem_from_npz(row):
    z = np.load(ROOT / "data/processed/large_chunks.npz")
    S, lin, cost = z[f"S_{row}"], z[f"lin_{row}"], z[f"cost_{row}"]
    B, x0, const = float(z[f"B_{row}"]), z[f"x0_{row}"].astype(bool), float(z[f"const_{row}"])
    Ss = (S + S.T) / 2
    return np.diag(Ss) + lin, 2 * np.triu(Ss, 1), cost, B, x0, const


def chunks(runs, workers, enc, kind, sweeps):
    import pandas as pd

    sel = pd.read_csv(ROOT / "results/large_chunks.csv")
    sel = sel[sel.selected].row.tolist()
    out = ROOT / "results/ket_sa_large_chunks.csv"
    for row in sel:
        a, W, cost, B, _x0, const = chunk_problem_from_npz(row)
        n = len(a)
        X = all_x(n)
        e0 = qubo_energy(a, W, 0.0, X)
        feas = X @ cost <= B + 1e-6
        kstar = int(np.flatnonzero(feas)[np.argmin(e0[feas])])
        opt = float(e0[kstar])
        near = feas & (e0 - opt <= C.NEAR_TOL * abs(opt + const))
        if enc == "lagrange":
            scale = max(np.abs(a).max(), np.abs(W).max())
            mus = scale * C.geomspace(C.MU_GRID_CHUNK)
            val = next((float(m) for m in mus if feas[np.argmin(e0 + m * (X @ cost) / B)]),
                       float(mus[-1]))
        else:
            val = exact_A(e0, slack_min_penalty(cost, B, X), kstar)
        print(f"chunk {row}: {enc} = {val}", flush=True)
        evaluate("large", a, W, cost, B, e0, kstar, near, feas, enc, val, kind, sweeps, runs,
                 workers, out, dict(tier="large", chunk_row=row, seed=0))


# ---------------------------------------------------------------- whole 200-cell map
def _fw():
    import fog_of_war_demo as F
    from prepare_data import load_cells

    df = load_cells(ROOT / "data/amazon/large/cells.csv")
    meta = json.loads((ROOT / "data/amazon/large/meta.json").read_text())
    return F, F.FogOfWar(df, meta)


def fow(spec, workers, enc, sweeps, per_chunk):
    """Fog of War with Ket SA as the chunk solver: per_chunk SA runs per chunk (parallel), keep the
    best plan within budget by the true objective, or the chunk's current plan."""
    from large_benchmark import describe

    from bf_dcqo import chunk_problem

    a0, b0 = (int(v) for v in spec.split(":"))
    for run in range(a0, b0):
        F, fw = _fw()
        calls = iter(range(10**6))

        def solve(chunk, fw=fw, run=run, calls=calls):
            S, lin, cost, B, x0 = chunk_problem(fw, chunk)
            Ss = (S + S.T) / 2
            a, W = np.diag(Ss) + lin, 2 * np.triu(Ss, 1)
            n = len(a)
            if enc == "lagrange":
                scale = max(np.abs(a).max(), np.abs(W).max())
                X = all_x(n)
                e0 = qubo_energy(a, W, 0.0, X)
                mus = scale * C.geomspace(C.MU_GRID_CHUNK)
                val = next((float(m) for m in mus if X[np.argmin(e0 + m * (X @ cost) / B)]
                            @ cost <= B + 1e-6), float(mus[-1]))
                a2, W2, c2 = lagrange(a, W, cost, B, val)
            else:
                a2, W2, c2 = slack(a, W, cost, B, fow.A)
            ham = KetIsing(a2, W2, c2)
            nt = len(a2)
            sched = schedule(a2, W2, nt, C.KET_SA["schedule"], sweeps, (a, W))
            res = run_many(ham, nt, sched, per_chunk, workers, run * 1000 + next(calls))
            best_x = np.asarray(x0, bool)
            best_E = float(best_x @ S @ best_x + lin @ best_x) if cost @ best_x <= B + 1e-6 \
                else np.inf
            for s, _, _ in res:
                x = np.array([(s >> (nt - 1 - i)) & 1 for i in range(n)], bool)
                if cost @ x <= B + 1e-6:
                    e = float(x @ S @ x + lin @ x)
                    if e < best_E - 1e-12:
                        best_E, best_x = e, x
            new = fw.x.copy()
            new[np.array(chunk)] = best_x
            return new

        fw.solve_chunk = solve
        t = time.perf_counter()
        energies = [fw.energy()]
        F.explore(fw, energies)
        append(ROOT / "results/ket_sa_large_fow.csv",
               dict(solver=f"Fog of War + Ket SA [{enc}, {sweeps} sweeps, {per_chunk} runs/chunk]",
                    run=run, chunks=len(energies) - 1, seconds=round(time.perf_counter() - t, 1),
                    **describe(fw, fw.x.copy())))


fow.A = C.KET_SA["slack_A_large"]  # slack penalty for chunks inside Fog of War


def numpy_sa_min(a, W, restarts=C.KET_SA["pick_mu_restarts"],
                 sweeps=C.KET_SA["pick_mu_sweeps"], seed=0):
    """Best state of a fast vectorised SA on E = a.x + x^T triu(W) x (to pick mu on 200 cells)."""
    rng = np.random.default_rng(seed)
    n = len(a)
    Ws = np.triu(W, 1) + np.triu(W, 1).T
    xs = rng.integers(0, 2, (restarts, n)).astype(float)
    T0 = _t_accept(a, W)
    for T in np.geomspace(T0, T0 / C.KET_SA["t_ratio"], sweeps):
        for i in rng.permutation(n):
            dE = (1 - 2 * xs[:, i]) * (a[i] + xs @ Ws[i])
            acc = rng.random(restarts) < np.exp(np.minimum(0.0, -dE / T))
            xs[acc, i] = 1 - xs[acc, i]
    E = xs @ a + np.einsum("ki,ij,kj->k", xs, np.triu(W, 1), xs)
    return xs[int(np.argmin(E))].astype(bool)


def pick_mu_whole(a, W, cost, B):
    """Smallest mu (grid) whose penalty minimum, estimated by numpy_sa_min, is within budget."""
    scale = max(np.abs(a).max(), np.abs(W).max())
    for m in scale * C.geomspace(C.MU_GRID_WHOLE_MAP):
        x = numpy_sa_min(a + m * cost / B, W)
        if cost @ x <= B + 1e-6:
            return float(m)
    return float(scale * C.MU_GRID_WHOLE_MAP[1])


def whole(runs, workers, enc, sweeps):
    """Ket SA on all 200 cells at once (+ K slack qubits for the slack encoding)."""
    from large_benchmark import describe

    _F, fw = _fw()
    S = fw.S
    a, W = np.diag(S).copy(), 2 * np.triu(S, 1)
    cost, B = fw.cost, fw.B
    if enc == "lagrange":
        if whole.mu is None:
            whole.mu = pick_mu_whole(a, W, cost, B)
        print(f"whole map: mu = {whole.mu:.4g}", flush=True)
        a2, W2, c2 = lagrange(a, W, cost, B, whole.mu)
    else:
        a2, W2, c2 = slack(a, W, cost, B, whole.A)
    nt, n = len(a2), len(a)
    sched = schedule(a2, W2, nt, C.KET_SA["schedule"], sweeps, (a, W))
    t = time.perf_counter()
    res = run_many(KetIsing(a2, W2, c2), nt, sched, runs, workers, 7)
    for r, (s, e, secs) in enumerate(res):
        x = np.array([(s >> (nt - 1 - i)) & 1 for i in range(n)], bool)
        feasible = bool(cost @ x <= B + 1e-6)
        append(ROOT / "results/ket_sa_large_whole.csv",
               dict(solver=f"Ket SA whole map [{enc}, {sweeps} sweeps]", run=r,
                    param=round(whole.mu if enc == "lagrange" else whole.A, 6),
                    within_budget=feasible, ket_energy=round(e, 6), sec_per_run=round(secs, 1),
                    wall_seconds=round(time.perf_counter() - t, 1), **describe(fw, x)))


whole.A, whole.mu = C.KET_SA["slack_A_large"], C.KET_SA["mu_whole_map"]

def _arg(i, default, cast=str):
    """Optional positional argument i; src/config.py value when it is missing."""
    return cast(sys.argv[i]) if len(sys.argv) > i else default


if __name__ == "__main__":
    job, K = sys.argv[1], C.KET_SA
    if job == "tune":
        tune(sys.argv[2], sys.argv[3], sys.argv[4], _arg(5, K["runs"], int),
             _arg(6, K["workers"], int))
    elif job == "chunks":
        chunks(_arg(2, K["runs"], int), _arg(3, K["workers"], int), _arg(4, K["encoding"]),
               _arg(5, K["schedule"]), _arg(6, K["sweeps"], int))
    elif job == "fow":
        fow.A = _arg(7, fow.A, float)
        fow(_arg(2, "0:3"), _arg(3, K["workers"], int), _arg(4, K["encoding"]),
            _arg(5, K["sweeps"], int), _arg(6, K["runs_per_chunk"], int))
    elif job == "whole":
        if len(sys.argv) > 6:
            whole.A = whole.mu = float(sys.argv[6])
        whole(_arg(2, K["workers"], int), _arg(3, K["workers"], int), _arg(4, K["encoding"]),
              _arg(5, K["whole_map_sweeps"], int))
