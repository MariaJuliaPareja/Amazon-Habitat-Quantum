"""Does the alternative Hamiltonian (Downloads/challenge4_habitat_protection_qaoa_corrigido.ipynb)
work better? Small and medium, by enumeration (2026-12-01).

Its model, reimplemented here in numpy from that notebook's `HabitatProtectionQUBO.build_qubo`:
  E0(x) = alpha sum_h (q_h - 1)^2 - beta sum_h q_h - gamma (sum_free_edges x_i x_j + sum_i d_i x_i),
  q_h = sum_i a_ih x_i / (T_h - A_h) (habitats with a deficit), d_i = protected neighbours of i;
  QUBO = E0 + lambda (c.x / B + s - 1)^2, s = sum_k 2^k s_k / (2^K - 1), K slack qubits;
  lambda calibrated as in its `calibrate_budget`: start at 3, double until the lowest infeasible
  energy (best slack per plan) exceeds the lowest feasible one, then x1.2 if still certified.
  Defaults alpha = 1, beta = 0.2, gamma = 0.15, K = 3 (its run cell).

Reported per tier and K: lambda, qubits, whether the QUBO minimum is the budget-constrained
optimum of its own E0 (slack resolution can move it), and the plans (ours vs its) in plain terms.
Per shot on its QUBO (K = 3): BF-DCQO (toolkit, Ket, 10 x 1000, pooled exact states, seeds 0-2)
and Ket SA (price-free: the slack penalty is already in the Hamiltonian; tuned, 100 sweeps, 56
runs). Metrics: p_opt = P(x is the constrained optimum of E0), p_near = P(within budget and E0
within 1 % of it), p_feas.

usage: python -I scripts/alt_hamiltonian.py <conserv_parent> <data> <tier> [K for per-shot runs]
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402

ALT = C.ALT_HAMILTONIAN
ALPHA, BETA, GAMMA = ALT["alpha"], ALT["beta"], ALT["gamma"]


class AltModel:
    def __init__(self, df, meta, K):
        free = df[df.status == "free"].reset_index(drop=True)
        prot = set(df.loc[df.status == "protected", "cell_id"])
        idx = {c: i for i, c in enumerate(free.cell_id)}
        self.n, self.K, self.B = len(free), K, float(meta["budget"])
        self.c = free.cost.to_numpy(float)
        self.ct = self.c / self.B
        A, self.hab, self.target, self.already, self.area = [], [], [], [], []
        for h, info in meta["targets"].items():
            T, Ah = float(info["target_ha"]), float(info["already_protected_ha"])
            if T - Ah > 0:
                self.hab.append(h)
                self.target.append(T)
                self.already.append(Ah)
                self.area.append(free[f"{h}_ha"].to_numpy(float))
                A.append(self.area[-1] / (T - Ah))
        self.At = np.array(A)
        self.d = np.zeros(self.n)
        self.edges = []
        for i, nb in enumerate(free.neighbors.astype(str)):
            for t in nb.split(";"):
                if not t.strip() or t == "nan":
                    continue
                j = int(t)
                if j in prot:
                    self.d[i] += 1
                elif j in idx and i < idx[j]:
                    self.edges.append((i, idx[j]))
        self.sw = 2.0 ** np.arange(K) / (2**K - 1)

    def env_qubo(self):
        """E0 as (Q n x n symmetric, const): E0 = x^T Q x + const."""
        n = self.n
        Q = np.zeros((n, n))
        const = 0.0
        for a in self.At:
            Q += ALPHA * np.outer(a, a)
            Q[np.diag_indices(n)] += -2 * ALPHA * a - BETA * a
            const += ALPHA
        for i, j in self.edges:
            Q[i, j] -= GAMMA / 2
            Q[j, i] -= GAMMA / 2
        Q[np.diag_indices(n)] -= GAMMA * self.d
        return Q, const

    def full_qubo(self, lam):
        n, K = self.n, self.K
        Q = np.zeros((n + K, n + K))
        Qe, const = self.env_qubo()
        Q[:n, :n] = Qe
        w = np.concatenate([self.ct, self.sw])
        Q += lam * np.outer(w, w)
        Q[np.diag_indices(n + K)] -= 2 * lam * w
        return (Q + Q.T) / 2, const + lam

    def env_energy(self, X):
        X = X.astype(float)
        q = X @ self.At.T
        links = X @ self.d + sum(X[:, i] * X[:, j] for i, j in self.edges)
        return ALPHA * ((q - 1) ** 2).sum(1) - BETA * q.sum(1) - GAMMA * links

    def best_slack_penalty(self, X):
        L = 2**self.K - 1
        r = 1 - X @ self.ct
        m = np.clip(np.rint(r * L), 0, L)
        return (r - m / L) ** 2, m.astype(np.int64)

    def describe(self, x):
        x = np.asarray(x, float)
        cov = [min(1.0, (a0 + x @ ar) / t)
               for a0, ar, t in zip(self.already, self.area, self.target, strict=True)]
        links = int(x @ self.d + sum(x[i] * x[j] for i, j in self.edges))
        return dict(cells=int(x.sum()), budget_used=round(float(x @ self.c / self.B), 4),
                    mean_target_coverage=round(float(np.mean(cov)), 4), links=links,
                    **{f"cov_{h}": round(v, 4) for h, v in zip(self.hab, cov, strict=True)})


def all_x(n):
    ks = np.arange(2**n, dtype=np.int64)
    return ((ks[:, None] >> (n - 1 - np.arange(n))) & 1).astype(np.int8)  # var 0 = MSB


def calibrate(E0, P, feas, lam=ALT["lambda_start"], safety=ALT["lambda_safety"], max_lam=1e15):
    """The corrected notebook's calibrate_budget."""
    f0, fp, i0, ip = E0[feas], P[feas], E0[~feas], P[~feas]

    def margin(v):
        return float(np.min(i0 + v * ip) - np.min(f0 + v * fp))

    def ok(v):
        return margin(v) > max(1e-8, 1e-12 * v)

    while lam <= max_lam and not ok(lam):
        lam *= 2
    if lam * safety <= max_lam and ok(lam * safety):
        lam *= safety
    return lam


def out_row(path, row):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(row, flush=True)


def main():
    conserv, data, tier = sys.argv[1:4]
    K_run = int(sys.argv[4]) if len(sys.argv) > 4 else ALT["k_slack"]
    df = pd.read_csv(f"{data}/amazon/{tier}/cells.csv")
    meta = json.loads(Path(f"{data}/amazon/{tier}/meta.json").read_text())
    struct = ROOT / "results/alt_ham_structure.csv"
    plans = ROOT / "results/alt_ham_plans.csv"
    shots = ROOT / "results/alt_ham_pershot.csv"

    # our model's constrained optimum (same as results/cmp_*), for the plan comparison
    sys.argv = [sys.argv[0], conserv, data, "unused"]
    sys.path.insert(0, conserv)
    import ch4_bfdcqo_bench as b
    from conserv import Instance

    inst = Instance.load(f"{data}/amazon/{tier}")
    m0 = AltModel(df, meta, K_run)
    n = m0.n
    X = all_x(n)
    e_ours = b.energies(b.model(inst, 0.0), X)
    feas = X @ m0.c <= m0.B + 1e-9
    assert np.allclose(inst.c, m0.c), "cell order differs from conserv"
    k_ours = int(np.flatnonzero(feas)[np.argmin(e_ours[feas])])
    E0 = m0.env_energy(X)
    Qe, ce = m0.env_qubo()
    assert np.allclose(E0, np.einsum("ki,ij,kj->k", X.astype(float), Qe, X.astype(float)) + ce)
    k_env = int(np.flatnonzero(feas)[np.argmin(E0[feas])])
    out_row(plans, dict(tier=tier, plan="ours: constrained optimum of our model",
                        **m0.describe(X[k_ours])))
    out_row(plans, dict(tier=tier, plan="alternative: constrained optimum of its E0",
                        **m0.describe(X[k_env])))

    for K in ALT["k_tested"]:
        m = AltModel(df, meta, K)
        P, _ = m.best_slack_penalty(X)
        lam = calibrate(E0, P, feas)
        k_q = int(np.argmin(E0 + lam * P))
        Q, cq = m.full_qubo(lam)
        obj_scale = float(np.abs(Qe).max())
        out_row(struct, dict(
            tier=tier, K=K, qubits=n + K, lam=round(lam, 3),
            penalty_to_objective_coeff_ratio=round(float(np.abs(Q).max()) / obj_scale, 1),
            qubo_min_within_budget=bool(feas[k_q]), qubo_min_is_E0_optimum=bool(k_q == k_env),
            E0_of_qubo_min=round(float(E0[k_q]), 6), E0_optimum=round(float(E0[k_env]), 6),
            residual_penalty_at_E0_optimum=round(float(lam * P[k_env]), 6)))
        if K == 3 or k_q != k_env:
            out_row(plans, dict(tier=tier, plan=f"alternative: QUBO minimum, K = {K}",
                                **m.describe(X[k_q])))

    # ---- per shot on its QUBO (K_run slack qubits)
    from ket_sa import KetIsing, run_many, schedule
    from qhack.ket_backend import bf_dcqo_state, run_bf_dcqo
    from qhack.qubo import QUBO

    P, _ = m0.best_slack_penalty(X)
    lam = calibrate(E0, P, feas)
    Q, cq = m0.full_qubo(lam)
    nt = n + K_run
    near = feas & (E0 - E0[k_env] <= C.NEAR_TOL * abs(E0[k_env]))
    q = QUBO(nt)
    for i in range(nt):
        q.add_linear(i, float(Q[i, i]))
        for j in range(i + 1, nt):
            if Q[i, j] != 0:
                q.add_quadratic(i, j, float(2 * Q[i, j]))

    def metrics(prob_x):
        return dict(p_opt=float(prob_x[k_env]), p_near=float(prob_x[near].sum()),
                    p_feas=float(prob_x[feas].sum()))

    for seed in C.SEEDS:
        t = time.perf_counter()
        r = run_bf_dcqo(q, n_iter=C.BF_TOOLKIT["n_iter"], shots=C.BF_TOOLKIT["shots"], seed=seed)
        p = np.mean([np.abs(bf_dcqo_state(q, hb)) ** 2 for hb in r.biases], axis=0)
        px = p.reshape(2**n, 2**K_run).sum(1)        # slack = last K bits (var 0 = MSB)
        out_row(shots, dict(tier=tier, K=K_run, qubits=nt, lam=round(lam, 3), seed=seed,
                            solver="BF-DCQO (toolkit, Ket, 10 x 1000, pooled)", **metrics(px),
                            seconds=round(time.perf_counter() - t, 1)))

    W = 2 * np.triu(Q, 1)
    a = np.diag(Q).copy()
    W_env = 2 * np.triu(Qe, 1)
    sched = schedule(a, W, nt, C.KET_SA["schedule"], C.KET_SA["sweeps"],
                     (np.diag(Qe).copy(), W_env))
    t = time.perf_counter()
    res = run_many(KetIsing(a, W, cq), nt, sched, C.KET_SA["runs"], C.KET_SA["workers"], 0)
    keys = np.array([s >> K_run for s, _, _ in res])
    px = np.bincount(keys, minlength=2**n) / len(keys)
    out_row(shots, dict(tier=tier, K=K_run, qubits=nt, lam=round(lam, 3), seed=0,
                        solver="Ket SA (tuned, 100 sweeps, 56 runs)", **metrics(px),
                        seconds=round(time.perf_counter() - t, 1)))


if __name__ == "__main__":
    main()
