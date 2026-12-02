"""Simulated annealing (dwave-samplers) on the same priced QUBO as QA, QAOA and BF-DCQO.

SA is the SimulatedAnnealingSampler the teammates used for their SA and D-Wave QPU runs, with
Ocean's default schedule and sweeps, on the QUBO  H(x) + MU sum_i c_i x_i / B  (src/config.py).
Every read is one sample; metrics per sample as in scripts/quantum_compare.py:
  p_opt  = P(read is the exact best plan within budget)
  p_near = P(read within budget and H within NEAR_TOL of the best H within budget)
  p_feas = P(read within budget)
Jobs:
  small, medium  enumeration gives the optimum; MU by the config rule (unified_score.Tier)
  chunks         the 7 Fog-of-War chunks of large_compare.py (same chunk QUBO and MU rule)
  whole          all 200 cells at once; MU = smallest grid value (MU_GRID_WHOLE_MAP x scale) whose
                 lowest priced read of a 100-read SA run is within budget; also the teammates'
                 MU = 6.94 for comparison. Score: best feasible read vs the certified H*.
                 Also the unbalanced budget penalty that the BF-DCQO chunks use
                 (src/bf_dcqo.py budget_penalty, BF_PROJECT_PENALTY), and the same penalty
                 with the whole-map weights of src/classical_benchmarks.py; same reads, sweeps.
Output: results/final/sa_pershot.csv, results/final/sa_whole_map.csv

usage: python -I scripts/sa_dwave.py [whole]   (whole: only the whole-map job)
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from dwave.samplers import SimulatedAnnealingSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from unified_score import Tier  # noqa: E402

import config as C  # noqa: E402
from bf_dcqo import budget_penalty  # noqa: E402

OUT = ROOT / "results/final"
READS = C.SA_DWAVE["reads"]
CHUNK_ROWS = C.LARGE_CHUNK_ROWS
TEAM_MU_LARGE = 6.939440162425947  # solucao_dificil.json, "numpy SA" MU (too high, see STATE.md)


def sample(lin, quad, seed, reads=READS):
    """lin: (n,), quad: dict (i, j) -> coeff for i < j. Returns reads x n int8 array, seconds."""
    sa = SimulatedAnnealingSampler()
    t = time.perf_counter()
    # seed + 1: dwave-samplers seed 0 is degenerate (all reads identical, measured 2 Dec)
    ss = sa.sample_qubo({**{(i, i): float(v) for i, v in enumerate(lin)}, **quad},
                        num_reads=reads, seed=seed + 1)
    secs = time.perf_counter() - t
    n = len(lin)
    rec = ss.record.sample
    var = list(ss.variables)
    X = np.zeros((len(rec), n), np.int8)
    X[:, var] = rec
    return X, secs


def upper_quad(S):
    """x^T S x with S symmetric -> {(i, j): 2 S_ij} for i < j."""
    iu, ju = np.nonzero(np.triu(S, 1))
    return {(int(i), int(j)): float(2 * S[i, j]) for i, j in zip(iu, ju, strict=True)}


def metrics(H, feas, opt, key_opt, keys):
    near = feas & (H - opt <= C.NEAR_TOL * abs(opt))
    best = float(H[feas].min()) if feas.any() else float("nan")
    return dict(p_opt=float(np.mean(keys == key_opt)), p_near=float(near.mean()),
                p_feas=float(feas.mean()), best_feasible_H=best,
                gap_to_opt=best - opt if feas.any() else float("nan"))


def small_medium(rows):
    for tier in ("small", "medium"):
        t = Tier(tier)
        e = t.enumerate()
        opt = float(e["H"][e["kstar"]])
        pw = 2 ** np.arange(t.n - 1, -1, -1)
        lin = np.diag(t.S) + e["mu"] * t.cost / t.B
        quad = upper_quad(t.S)
        for seed in C.SEEDS:
            X, secs = sample(lin, quad, seed)
            H = t.H(X)
            feas = X @ t.cost <= t.B + 1e-6
            rows.append(dict(tier=tier, chunk_row="", seed=seed, solver="SA (dwave-samplers)",
                             mu=e["mu"], reads=len(X), seconds=round(secs, 3),
                             **metrics(H, feas, opt, e["kstar"], X @ pw)))
            print(rows[-1], flush=True)


def chunks(rows):
    z = np.load(ROOT / "data/processed/large_chunks.npz")
    for row in CHUNK_ROWS:
        S, lin0, cost = z[f"S_{row}"], z[f"lin_{row}"], z[f"cost_{row}"]
        B, const = float(z[f"B_{row}"]), float(z[f"const_{row}"])
        S = (S + S.T) / 2
        k = len(lin0)
        ks = np.arange(2**k, dtype=np.int64)
        X = ((ks[:, None] >> (k - 1 - np.arange(k))) & 1).astype(np.float64)
        e0 = np.einsum("ki,ij,kj->k", X, S, X, optimize=True) + X @ lin0
        feas_all = X @ cost <= B + 1e-6
        kstar = int(np.flatnonzero(feas_all)[np.argmin(e0[feas_all])])
        obj_scale = max(np.abs(S).max(), np.abs(lin0).max(), 1e-12)
        mus = obj_scale * C.geomspace(C.MU_GRID_CHUNK)
        mu = next((float(m) for m in mus if feas_all[int(np.argmin(e0 + m * (X @ cost) / B))]),
                  float(mus[-1]))
        del X
        pw = 2 ** np.arange(k - 1, -1, -1)
        lin = np.diag(S) + lin0 + mu * cost / B
        quad = upper_quad(S)
        for seed in C.SEEDS:
            Xs, secs = sample(lin, quad, seed)
            Xf = Xs.astype(float)
            E = np.einsum("ki,ij,kj->k", Xf, S, Xf) + Xf @ lin0 + const
            feas = Xs @ cost <= B + 1e-6
            rows.append(dict(tier="large chunks", chunk_row=row, seed=seed,
                             solver="SA (dwave-samplers)", mu=mu, reads=len(Xs),
                             seconds=round(secs, 3),
                             **metrics(E, feas, float(e0[kstar]) + const, kstar, Xs @ pw)))
            print(rows[-1], flush=True)


def whole_map():
    t = Tier("large")
    H_star = json.loads((ROOT / "results/classical_large.json").read_text())["optimum"]
    lin0, quad = np.diag(t.S), upper_quad(t.S)
    scale = max(np.abs(lin0).max(), np.abs(2 * np.triu(t.S, 1)).max())
    mu_pick = None
    for m in scale * C.geomspace(C.MU_GRID_WHOLE_MAP):
        X, _ = sample(lin0 + m * t.cost / t.B, quad, 0, reads=100)
        priced = t.H(X) + m * (X @ t.cost) / t.B
        if X[int(np.argmin(priced))] @ t.cost <= t.B + 1e-6:
            mu_pick = float(m)
            break
    obj_scale = max(np.abs(t.S).max(), 1e-12)
    pen = C.BF_PROJECT_PENALTY
    Sp, lp = budget_penalty(t.cost, t.B, pen["l1"] * obj_scale, pen["l2"] * obj_scale,
                            t.cost.mean())
    jobs = [("MU by the config rule", mu_pick, lin0 + mu_pick * t.cost / t.B, quad),
            ("teammates' MU", TEAM_MU_LARGE, lin0 + TEAM_MU_LARGE * t.cost / t.B, quad),
            ("unbalanced penalty (as BF-DCQO chunks)", float("nan"),
             np.diag(t.S + Sp) + lp, upper_quad(t.S + Sp))]
    # the visualizer branch's whole-map tuning (src/classical_benchmarks.py sa_qubo, l1 0.2,
    # l2 0.05), scored like every other row: best feasible read, no repair step
    Sq, lq = budget_penalty(t.cost, t.B, 0.2 * obj_scale, 0.05 * obj_scale, t.cost.mean())
    jobs.append(("unbalanced penalty, tuned on the whole map", float("nan"),
                 np.diag(t.S + Sq) + lq, upper_quad(t.S + Sq)))
    out = []
    for label, mu, lin, qd in jobs:
        for seed in C.SEEDS:
            X, secs = sample(lin, qd, seed)
            H = t.H(X)
            feas = X @ t.cost <= t.B + 1e-6
            i = int(np.flatnonzero(feas)[np.argmin(H[feas])]) if feas.any() else None
            out.append(dict(solver="SA (dwave-samplers), whole map", mu_rule=label,
                            mu=round(mu, 4), seed=seed, reads=len(X), seconds=round(secs, 2),
                            p_feas=float(feas.mean()),
                            p_opt=float(np.mean(np.all(X == t.x_of(
                                json.loads((ROOT / "results/classical_large.json")
                                           .read_text())["optimum_cells"]), axis=1))),
                            H=None if i is None else round(float(H[i]), 6),
                            gap_pct=None if i is None else round(
                                100 * (float(H[i]) - H_star) / abs(H_star), 3),
                            budget_used=None if i is None else round(
                                float(X[i] @ t.cost / t.B), 4),
                            cells="" if i is None else ";".join(map(str, t.cells_of(X[i])))))
            print(out[-1], flush=True)
    return out


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["whole"]:
        write(OUT / "sa_whole_map.csv", whole_map())
        return
    rows = []
    small_medium(rows)
    chunks(rows)
    write(OUT / "sa_pershot.csv", rows)
    write(OUT / "sa_whole_map.csv", whole_map())


if __name__ == "__main__":
    main()
