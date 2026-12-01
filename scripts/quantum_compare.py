"""Ch4 small/medium: BF-DCQO vs other quantum strategies, per-shot metrics (scratch).

Same model and Lagrangian QUBO as ch4_bfdcqo_bench.py (imported). Metrics per shot of the final
distribution: p_opt = P(exact constrained optimum), p_near = P(feasible and within 1 % of it),
p_feas. Also circuit evaluations used to get there, two-qubit gates (CNOT-equivalents) per final
circuit, and seconds. Finals use 200,000 shots from the exact state (BF-DCQO: exact mean of its 10
iteration states). XY-QAOA: ring XY mixer at fixed k, k = 3, 4, 5, best k and all-k average shown.
Classical controls: vectorised Metropolis, 10,000 independent restarts, 30 sweeps, either on the
same QUBO or on the objective with the budget as a hard constraint.

usage: python -I quantum_compare.py <old_scripts> <conserv_parent> <data> <tier> <seed> <out_csv>
"""

import csv
import sys
import time

import numpy as np

old_scripts, conserv, data, tier, seed, out = sys.argv[1:7]
seed = int(seed)
sys.argv = [sys.argv[0], conserv, data, "unused"]
sys.path.insert(0, old_scripts)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, conserv)
import ch4_bfdcqo_bench as b  # noqa: E402
from conserv import Instance  # noqa: E402
from qhack.ket_backend import (  # noqa: E402
    bf_dcqo_state,
    digitized_annealing_state,
    run_bf_dcqo,
    run_falqon,
    run_qaoa,
    run_rqaoa,
    run_warm_start_qaoa,
    run_xy_qaoa,
)

import config as C  # noqa: E402

SHOTS_FINAL = C.OTHER_QUANTUM["shots_final"]
MAXITER = C.OTHER_QUANTUM["maxiter"]

inst = Instance.load(f"{data}/amazon/{tier}")
n = inst.N
X = b.all_x(n)
feas = X @ inst.c <= inst.B + 1e-9
q0 = b.model(inst, 0.0)
e0 = b.energies(q0, X)
kstar = int(np.flatnonzero(feas)[np.argmin(e0[feas])])
opt = float(e0[kstar])
near = feas & (e0 <= opt + C.NEAR_TOL * abs(opt))
mu = next(float(m) for m in C.geomspace(C.MU_GRID_SMALL_MEDIUM)
          if feas[np.argmin(b.energies(b.model(inst, m), X))])
q = b.model(inst, mu)
E = len(q.to_ising().J)
print(f"{tier} n={n} couplings={E} k_opt={int(X[kstar].sum())} n_near={int(near.sum())}",
      flush=True)
rows = []


def report(name, prob, evals, cnot, secs):
    """prob: length-2^n distribution of one shot."""
    r = dict(tier=tier, seed=seed, solver=name, p_opt=float(prob[kstar]),
             p_near=float(prob[near].sum()), p_feas=float(prob[feas].sum()),
             circuit_evals=evals, cnot_per_circuit=cnot, seconds=round(secs, 1))
    rows.append(r)
    print(f"  {name:28s} p_opt {r['p_opt']:.2e} p_near {r['p_near']:.2e} "
          f"p_feas {r['p_feas']:.2f} evals {evals} cnot {cnot} {r['seconds']}s", flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def from_counts(counts):
    p = np.zeros(2**n)
    for k, c in counts.items():
        p[k] += c
    return p / p.sum()


# --- baselines
report("uniform random", np.full(2**n, 2.0**-n), 0, 0, 0.0)


def metropolis(qubo, hard, restarts=C.SA_RESTARTS["restarts"], sweeps=C.SA_RESTARTS["sweeps"]):
    rng = np.random.default_rng(seed)
    a = np.zeros(n)
    W = np.zeros((n, n))
    for i, v in qubo.linear.items():
        a[i] += v
    for (i, j), v in qubo.quadratic.items():
        W[i, j] += v
        W[j, i] += v
    xs = np.zeros((restarts, n))
    if not hard:
        xs = rng.integers(0, 2, (restarts, n)).astype(float)
    cost = xs @ inst.c
    scale = max(np.abs(a).max(), np.abs(W).max())
    for T in np.geomspace(scale, scale * 1e-2, sweeps):
        for i in rng.permutation(n):
            d = 1 - 2 * xs[:, i]
            dE = d * (a[i] + xs @ W[i])
            acc = rng.random(restarts) < np.exp(np.minimum(0.0, -dE / T))
            if hard:
                acc &= cost + d * inst.c[i] <= inst.B + 1e-9
            xs[acc, i] += d[acc]
            cost[acc] += d[acc] * inst.c[i]
    keys = (xs @ (2 ** np.arange(n - 1, -1, -1))).astype(np.int64)
    return np.bincount(keys, minlength=2**n) / restarts


for hard, qubo, name in ((False, q, "SA restarts (same QUBO)"),
                         (True, q0, "SA restarts (hard budget)")):
    t = time.perf_counter()
    report(name, metropolis(qubo, hard), 0, 0, time.perf_counter() - t)

# --- BF-DCQO and digitized annealing
t = time.perf_counter()
r = run_bf_dcqo(q, n_iter=C.BF_TOOLKIT["n_iter"], shots=C.BF_TOOLKIT["shots"], seed=seed)
prob = np.mean([np.abs(bf_dcqo_state(q, hb)) ** 2 for hb in r.biases], axis=0)
report("BF-DCQO (10 iterations)", prob, 10, 8 * E, time.perf_counter() - t)
last = np.abs(bf_dcqo_state(q, r.biases[-1])) ** 2
report("BF-DCQO last iteration", last, 10, 8 * E, 0.0)
first = np.abs(bf_dcqo_state(q, np.zeros(n))) ** 2
report("DCQO, no bias (1 shot type)", first, 1, 8 * E, 0.0)
t = time.perf_counter()
report("digitized annealing K=50", np.abs(digitized_annealing_state(q)) ** 2, 1, 100 * E,
       time.perf_counter() - t)

# --- variational and feedback methods
for p in (1, 3):
    t = time.perf_counter()
    r = run_qaoa(q, p=p, shots=SHOTS_FINAL, maxiter=MAXITER, seed=seed)
    report(f"QAOA p={p}", from_counts(r.counts), r.n_evals, 2 * E * p, time.perf_counter() - t)
t = time.perf_counter()
r = run_qaoa(q, p=3, shots=SHOTS_FINAL, maxiter=MAXITER, seed=seed, cvar_alpha=0.1)
report("CVaR-QAOA p=3", from_counts(r.counts), r.n_evals, 6 * E, time.perf_counter() - t)
t = time.perf_counter()
r = run_warm_start_qaoa(q, p=1, shots=SHOTS_FINAL, maxiter=MAXITER, seed=seed)
report("warm-start QAOA p=1", from_counts(r.counts), r.n_evals, 2 * E, time.perf_counter() - t)
t = time.perf_counter()
r = run_falqon(q, n_layers=C.OTHER_QUANTUM["falqon_layers"], dt=C.OTHER_QUANTUM["falqon_dt"],
               shots=SHOTS_FINAL, seed=seed)
report("FALQON 30 layers", from_counts(r.counts), 30, 60 * E, time.perf_counter() - t)
t = time.perf_counter()
r = run_rqaoa(q, n_cutoff=6, p=1, maxiter=MAXITER, seed=seed)
key = int("".join(str(int(v)) for v in r.__dict__.get("best_x", getattr(r, "x", []))), 2)
one = np.zeros(2**n)
one[key] = 1.0
report("RQAOA (single answer)", one, -1, 2 * E, time.perf_counter() - t)

# --- fixed-k XY mixer (budget as cell count)
for qubo, label in ((q0, "XY-QAOA p=2, no penalty"), (q, "XY-QAOA p=2, penalty")):
    per_k = {}
    t = time.perf_counter()
    evals = 0
    for k in (3, 4, 5):
        r = run_xy_qaoa(qubo, [list(range(n))], p=2, shots=SHOTS_FINAL, maxiter=MAXITER,
                        seed=seed, hamming=[k])
        per_k[k] = from_counts(r.counts)
        evals += r.n_evals
        report(f"{label} k={k}", per_k[k], r.n_evals, 2 * E * 2 + 8 * n, 0.0)
    report(f"{label} sweep k=3..5", np.mean(list(per_k.values()), axis=0), evals,
           2 * E * 2 + 8 * n, time.perf_counter() - t)
for k in (3, 4, 5):
    shell = (X.sum(1) == k).astype(float)
    report(f"uniform random at k={k}", shell / shell.sum(), 0, 0, 0.0)
