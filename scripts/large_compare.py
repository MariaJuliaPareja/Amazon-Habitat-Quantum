"""Large (200 cells): the small/medium per-shot comparison (scripts/quantum_compare.py,
scripts/olp_backends.py solve), run on real Fog-of-War chunks of the large map.

The whole map cannot be enumerated (2^200 plans), so the unit of comparison is a chunk: a <= 20-cell
sub-problem with the rest of the plan fixed, exactly what every chunk solver sees inside the Fog of
War loop (objective x^T S x + lin.x with the outside cells as local fields, remaining budget B).
Chunks are recorded from the deterministic exact-chunk Fog-of-War run (24 chunks, H = -1.87385, the
same as results/large_benchmark.csv), then each selected chunk is enumerated (2^20 plans) to get
its exact constrained optimum. Selected: every 20-cell chunk that changes the plan (the run
converges at chunk 8; later chunks already hold their optimum), plus the first converged chunk.

Metrics per shot, as for small/medium: p_opt = P(exact constrained chunk optimum), p_near =
P(within budget and within 1 % of it, the 1 % taken of the WHOLE-MAP objective H at the chunk
optimum, so it is comparable to the large H values), p_feas = P(within budget).

Methods: everything run on small/medium (quantum_compare.py: uniform, SA on the same QUBO, SA with
hard budget, toolkit BF-DCQO pooled/last/no bias, digitized annealing, QAOA p=1,3, CVaR-QAOA,
warm-start QAOA, FALQON, RQAOA, XY-QAOA at fixed k; olp_backends.py: toolkit BF-DCQO per simulator
Ket/Qiskit/QLM), plus what only the large runs used: the project BF-DCQO (src/bf_dcqo.py, warm
start, unbalanced penalty, 6 x 4000 shots) and its null model (same loop, circuit replaced by
product-state sampling of the start state). The XY rows use k = k_opt - 1, k_opt, k_opt + 1.

usage:
  python -I scripts/large_compare.py chunks
      -> data/processed/large_chunks.npz (local only) + results/large_chunks.csv
  python -I scripts/large_compare.py compare <chunk_row> <seed> <methods: all|backends> <backends>
      e.g. compare 7 0 all ket,qiskit   or   compare 7 0 backends qlm
      -> results/large_cmp_<chunk_row>_<seed>_<methods>.csv
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import config as C  # noqa: E402
import fog_of_war_demo as F  # noqa: E402
from prepare_data import load_cells  # noqa: E402

NPZ = ROOT / "data/processed/large_chunks.npz"
SHOTS_FINAL = C.OTHER_QUANTUM["shots_final"]
MAXITER = C.OTHER_QUANTUM["maxiter"]
TK = C.BF_TOOLKIT


def all_x(k):
    ks = np.arange(2**k, dtype=np.int64)
    return ((ks[:, None] >> (k - 1 - np.arange(k))) & 1).astype(np.int8)  # var 0 = MSB


def chunk_energies(S, lin, X):
    Xf = X.astype(np.float64)
    return np.einsum("ki,ij,kj->k", Xf, S, Xf, optimize=True) + Xf @ lin


# ---------------------------------------------------------------- 1. record the chunks
def record():
    from bf_dcqo import budget_penalty, chunk_problem

    df = load_cells(ROOT / "data/amazon/large/cells.csv")
    meta = json.loads((ROOT / "data/amazon/large/meta.json").read_text())
    fw = F.FogOfWar(df, meta)
    recs = []

    def on_load(it, seed, chunk, tabu, phase):
        S, lin, cost, B, x0 = chunk_problem(fw, chunk)
        xc = np.asarray(x0, float)
        recs.append(dict(it=it, phase=phase, chunk=np.array(chunk), S=S, lin=lin, cost=cost,
                         B=float(B), x0=np.asarray(x0, bool),
                         const=fw.energy() - float(xc @ S @ xc + lin @ xc)))

    energies = [fw.energy()]
    F.explore(fw, energies, on_load=on_load)
    print(f"exact Fog of War: H = {energies[-1]:.5f}, {len(recs)} chunks", flush=True)

    rows = []
    for r, rec in enumerate(recs):
        S, lin, cost, B = rec["S"], rec["lin"], rec["cost"], rec["B"]
        k = len(lin)
        X = all_x(k)
        e = chunk_energies(S, lin, X)
        feas = X @ cost <= B + 1e-6
        ks = int(np.flatnonzero(feas)[np.argmin(e[feas])])
        opt = float(e[ks])
        H_opt = opt + rec["const"]
        near = feas & (e - opt <= C.NEAR_TOL * abs(H_opt))
        free_min = int(np.argmin(e))
        obj_scale = max(np.abs(S).max(), np.abs(lin).max(), 1e-12)
        pen = C.BF_PROJECT_PENALTY
        Sp, lp = budget_penalty(cost, B, pen["l1"] * obj_scale, pen["l2"] * obj_scale,
                                max(cost.mean(), 1e-12))
        unb = int(np.argmin(chunk_energies(S + Sp, lin + lp, X)))
        x0key = int(rec["x0"].astype(np.int64) @ (2 ** np.arange(k - 1, -1, -1)))
        rows.append(dict(row=r, it=rec["it"], phase=rec["phase"], k=k, B=round(B, 2),
                         budget_binds=bool(not feas[free_min]), k_opt=int(X[ks].sum()),
                         H_opt=round(H_opt, 6), H_x0=round(float(e[x0key]) + rec["const"], 6),
                         opt_is_x0=bool(ks == x0key), n_feasible=int(feas.sum()),
                         n_near=int(near.sum()), unbalanced_penalty_min_is_opt=bool(unb == ks)))
        print(rows[-1], flush=True)
    # every 20-cell chunk that changes the plan (optimum != current plan), plus the first chunk
    # after convergence (the solver must keep the plan it already holds)
    cand = [r["row"] for r in rows if r["k"] == 20 and r["budget_binds"]]
    pick = [r for r in cand if not rows[r]["opt_is_x0"]]
    pick += [r for r in cand if rows[r]["opt_is_x0"]][:1]
    for r in rows:
        r["selected"] = r["row"] in pick
    with open(ROOT / "results/large_chunks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(NPZ, **{f"{key}_{r}": np.asarray(rec[key]) for r, rec in enumerate(recs)
                     for key in ("chunk", "S", "lin", "cost", "B", "x0", "const", "it")})
    print(f"{len(cand)} chunks with 20 cells and a binding budget; selected rows {pick}")


# ---------------------------------------------------------------- 2. compare on one chunk
def compare(row, seed, methods, backends):
    from qhack.qubo import QUBO

    z = np.load(NPZ)
    S, lin, cost = z[f"S_{row}"], z[f"lin_{row}"], z[f"cost_{row}"]
    B, x0, const = float(z[f"B_{row}"]), z[f"x0_{row}"].astype(bool), float(z[f"const_{row}"])
    k = len(lin)
    X = all_x(k)
    e0 = chunk_energies(S, lin, X)
    feas = X @ cost <= B + 1e-6
    kstar = int(np.flatnonzero(feas)[np.argmin(e0[feas])])
    opt = float(e0[kstar])
    near = feas & (e0 - opt <= C.NEAR_TOL * abs(opt + const))
    k_opt = int(X[kstar].sum())
    pw = 2 ** np.arange(k - 1, -1, -1)

    def qubo(extra_lin):
        q = QUBO(k)
        for i in range(k):
            q.add_linear(i, float(S[i, i] + lin[i] + extra_lin[i]))
            for j in range(i + 1, k):
                if S[i, j] != 0:
                    q.add_quadratic(i, j, float(2 * S[i, j]))
        return q

    q0 = qubo(np.zeros(k))
    obj_scale = max(np.abs(S).max(), np.abs(lin).max(), 1e-12)
    mus = obj_scale * C.geomspace(C.MU_GRID_CHUNK)
    pen_min = [int(np.argmin(e0 + m * (X @ cost) / B)) for m in mus]
    mu_i = next((i for i, km in enumerate(pen_min) if feas[km]), len(mus) - 1)
    mu = float(mus[mu_i])
    q = qubo(mu * cost / B)
    E = len(q.to_ising().J)
    gap = not any(km == kstar for km in pen_min)
    print(f"chunk row {row}: k={k} couplings={E} k_opt={k_opt} n_near={int(near.sum())} "
          f"mu={mu:.3g} penalty-min-feasible={feas[pen_min[mu_i]]} duality_gap={gap}", flush=True)
    tag = "all" if methods == "all" else "backends"
    out = ROOT / f"results/large_cmp_{row}_{seed}_{tag}.csv"
    rows = []

    def report(name, prob, evals, cnot, secs):
        r = dict(tier="large", chunk_row=row, k=k, seed=seed, solver=name,
                 p_opt=float(prob[kstar]), p_near=float(prob[near].sum()),
                 p_feas=float(prob[feas].sum()), circuit_evals=evals, cnot_per_circuit=cnot,
                 seconds=round(secs, 1), duality_gap=gap)
        rows.append(r)
        print(f"  {name:34s} p_opt {r['p_opt']:.2e} p_near {r['p_near']:.2e} "
              f"p_feas {r['p_feas']:.2f} evals {evals} cnot {cnot} {r['seconds']}s", flush=True)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    def from_counts(counts):
        p = np.zeros(2**k)
        for key, c in counts.items():
            p[int(key)] += c
        return p / p.sum()

    # --- toolkit BF-DCQO per simulator (olp_backends.py job_solve)
    from olp_backends import BACKENDS
    from qhack import bfdcqo as _bf

    for name in backends:
        fn = BACKENDS[name]
        probs = []

        def sample(hb, rng, fn=fn, probs=probs):
            p = np.abs(fn(q, hb)) ** 2
            p = p / p.sum()
            probs.append(p)
            draws = rng.choice(2**k, size=1000, p=p)
            ks, cs = np.unique(draws, return_counts=True)
            return {int(a): int(c) for a, c in zip(ks, cs, strict=True)}

        t = time.perf_counter()
        _bf.bf_loop(q, sample, TK["n_iter"], TK["cvar_alpha"], TK["kappa"], TK["signed_final"],
                    seed, None)
        report(f"BF-DCQO toolkit [{name}]", np.mean(probs, axis=0), 10, 8 * E,
               time.perf_counter() - t)
    if methods != "all":
        return

    from qhack.ket_backend import (
        bf_dcqo_state,
        digitized_annealing_state,
        run_bf_dcqo,
        run_falqon,
        run_qaoa,
        run_rqaoa,
        run_warm_start_qaoa,
        run_xy_qaoa,
    )

    # --- baselines
    report("uniform random", np.full(2**k, 2.0**-k), 0, 0, 0.0)

    def metropolis(qq, hard, restarts=C.SA_RESTARTS["restarts"], sweeps=C.SA_RESTARTS["sweeps"]):
        rng = np.random.default_rng(seed)
        a = np.zeros(k)
        W = np.zeros((k, k))
        for i, v in qq.linear.items():
            a[i] += v
        for (i, j), v in qq.quadratic.items():
            W[i, j] += v
            W[j, i] += v
        xs = np.zeros((restarts, k)) if hard else rng.integers(0, 2, (restarts, k)).astype(float)
        cst = xs @ cost
        scale = max(np.abs(a).max(), np.abs(W).max())
        for T in np.geomspace(scale, scale * 1e-2, sweeps):
            for i in rng.permutation(k):
                d = 1 - 2 * xs[:, i]
                dE = d * (a[i] + xs @ W[i])
                acc = rng.random(restarts) < np.exp(np.minimum(0.0, -dE / T))
                if hard:
                    acc &= cst + d * cost[i] <= B + 1e-6
                xs[acc, i] += d[acc]
                cst[acc] += d[acc] * cost[i]
        return np.bincount((xs @ pw).astype(np.int64), minlength=2**k) / restarts

    if C.RUN["classical_sa"]:
        for hard, qq, name in ((False, q, "SA restarts (same QUBO)"),
                               (True, q0, "SA restarts (hard budget)")):
            t = time.perf_counter()
            report(name, metropolis(qq, hard), 0, 0, time.perf_counter() - t)

    # --- project BF-DCQO (src/bf_dcqo.py) and its null model, per shot from recorded samples
    if C.RUN["bf_dcqo"]:
        import bf_dcqo as P

        rec = []
        ket_sample = P.sample

        def recording_sample(qq, shots):
            res = ket_sample(qq, shots=shots).get()
            rec.append(dict(res))

            class _R:
                def get(self, res=res):
                    return res
            return _R()

        P.sample = recording_sample
        t = time.perf_counter()
        try:
            P.bf_dcqo(S, lin, cost, B, x0=x0, seed=seed, **C.BF_PROJECT)
        finally:
            P.sample = ket_sample
        secs = time.perf_counter() - t
        pooled = {}
        for c in rec:
            for key, v in c.items():
                pooled[key] = pooled.get(key, 0) + v
        report("BF-DCQO project (6 x 4000, warm)", from_counts(pooled), 6, -1, secs)
        report("BF-DCQO project, last iteration", from_counts(rec[-1]), 6, -1, 0.0)

    if C.RUN["null_model"]:
        rng = np.random.default_rng(seed)
        hb = C.BF_PROJECT["warm"] * (1 - 2 * x0.astype(float))
        null_counts = []
        t = time.perf_counter()
        for _ in range(C.BF_PROJECT["n_iter"]):
            p1 = np.sin(np.arctan2(C.BF_PROJECT["hx"], hb) / 2) ** 2
            Xs = (rng.random((C.BF_PROJECT["shots"], k)) < p1).astype(np.int64)
            keys, cs = np.unique(Xs @ pw, return_counts=True)
            null_counts.append(dict(zip(keys.tolist(), cs.tolist(), strict=True)))
            Xb = X[keys].astype(float)
            e = e0[keys]
            f = feas[keys]
            if f.any():
                fi = np.flatnonzero(f)
                order = fi[np.argsort(e[fi])]
                cum = np.cumsum(cs[order])
                sel = order[: max(1, int(np.searchsorted(cum, C.BF_PROJECT["top"] * cum[-1])) + 1)]
                w = cs[sel] / cs[sel].sum()
                hb = w @ (1 - 2 * Xb[sel])
        pooled = {}
        for c in null_counts:
            for key, v in c.items():
                pooled[key] = pooled.get(key, 0) + v
        report("null model (project loop, no circuit)", from_counts(pooled), 0, 0,
               time.perf_counter() - t)

    # --- toolkit BF-DCQO and digitized annealing (quantum_compare.py)
    if C.RUN["bf_dcqo"]:
        t = time.perf_counter()
        r = run_bf_dcqo(q, n_iter=TK["n_iter"], shots=TK["shots"], seed=seed)
        prob = np.mean([np.abs(bf_dcqo_state(q, hb)) ** 2 for hb in r.biases], axis=0)
        report("BF-DCQO (10 iterations)", prob, 10, 8 * E, time.perf_counter() - t)
        report("BF-DCQO last iteration", np.abs(bf_dcqo_state(q, r.biases[-1])) ** 2,
               10, 8 * E, 0.0)
        report("DCQO, no bias", np.abs(bf_dcqo_state(q, np.zeros(k))) ** 2, 1, 8 * E, 0.0)
    if C.RUN["quantum_annealing"]:
        t = time.perf_counter()
        report("digitized annealing K=50", np.abs(digitized_annealing_state(q)) ** 2, 1, 100 * E,
               time.perf_counter() - t)

    # --- variational and feedback methods
    if C.RUN["other_quantum"]:
        for p in (1, 3):
            t = time.perf_counter()
            r = run_qaoa(q, p=p, shots=SHOTS_FINAL, maxiter=MAXITER, seed=seed)
            report(f"QAOA p={p}", from_counts(r.counts), r.n_evals, 2 * E * p,
                   time.perf_counter() - t)
        t = time.perf_counter()
        r = run_qaoa(q, p=3, shots=SHOTS_FINAL, maxiter=MAXITER, seed=seed, cvar_alpha=0.1)
        report("CVaR-QAOA p=3", from_counts(r.counts), r.n_evals, 6 * E, time.perf_counter() - t)
        t = time.perf_counter()
        r = run_warm_start_qaoa(q, p=1, shots=SHOTS_FINAL, maxiter=MAXITER, seed=seed)
        report("warm-start QAOA p=1", from_counts(r.counts), r.n_evals, 2 * E,
               time.perf_counter() - t)
        t = time.perf_counter()
        r = run_rqaoa(q, n_cutoff=6, p=1, maxiter=MAXITER, seed=seed)
        key = int("".join(str(int(v)) for v in r.__dict__.get("best_x", getattr(r, "x", []))), 2)
        one = np.zeros(2**k)
        one[key] = 1.0
        report("RQAOA (single answer)", one, -1, 2 * E, time.perf_counter() - t)

        # --- fixed-k XY mixer (budget as cell count), k around the optimum's cell count
        kk = [v for v in (k_opt - 1, k_opt, k_opt + 1) if 0 < v < k]
        for qq, label in ((q0, "XY-QAOA p=2, no penalty"), (q, "XY-QAOA p=2, penalty")):
            per_k, evals = {}, 0
            t = time.perf_counter()
            for v in kk:
                r = run_xy_qaoa(qq, [list(range(k))], p=2, shots=SHOTS_FINAL, maxiter=MAXITER,
                                seed=seed, hamming=[v])
                per_k[v] = from_counts(r.counts)
                evals += r.n_evals
                report(f"{label} k={v}", per_k[v], r.n_evals, 2 * E * 2 + 8 * k, 0.0)
            report(f"{label} sweep k={kk[0]}..{kk[-1]}", np.mean(list(per_k.values()), axis=0),
                   evals, 2 * E * 2 + 8 * k, time.perf_counter() - t)
        for v in kk:
            shell = (X.sum(1) == v).astype(float)
            report(f"uniform random at k={v}", shell / shell.sum(), 0, 0, 0.0)

    # --- slowest last, so everything else is saved first
    if C.RUN["falqon"]:
        t = time.perf_counter()
        r = run_falqon(q, n_layers=C.OTHER_QUANTUM["falqon_layers"],
                       dt=C.OTHER_QUANTUM["falqon_dt"], shots=SHOTS_FINAL, seed=seed)
        report("FALQON 30 layers", from_counts(r.counts), 30, 60 * E, time.perf_counter() - t)


if __name__ == "__main__":
    if sys.argv[1] == "chunks":
        record()
    else:
        compare(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4],
                [b for b in sys.argv[5].split(",") if b] if len(sys.argv) > 5
                else list(C.BACKENDS))
