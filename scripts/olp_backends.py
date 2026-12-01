"""Ket (Brazil) vs QLM (Eviden myQLM, the LNCC software stack) vs Qiskit on the Ch4 BF-DCQO circuit.

All three backends simulate the SAME circuit (qhack.bfdcqo.trotter_terms, as the toolkit's Ket and
QLM twins do) and run the SAME loop (qhack.bfdcqo.bf_loop: CVaR bias update, 10 iterations); only
the state-vector simulator differs. QLM here is myQLM on the OLP (CLinalg), not Qaptiva at LNCC.

Jobs (each appends one CSV row per measurement, so partial results survive):
  timing  identical circuit on the three backends, n = 12, 16, 20, 22: wall time (3 repeats) and
          fidelity |<psi_ket|psi_x>|^2.  -> results/olp_timing.csv
  solve   small and medium: BF-DCQO on each backend + classical SA with the budget enforced;
          per-shot P(optimum), P(within 1 %), P(within budget).  -> results/olp_solve.csv

usage: python -I scripts/olp_backends.py <timing|solve> <conserv_parent> <data_dir> [seeds...]
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from qhack import bfdcqo as _bf  # noqa: E402
from qhack.ket_backend import bf_dcqo_state as ket_state  # noqa: E402
from qhack.qlm_backend import bf_dcqo_state as qlm_state_raw  # noqa: E402
from qhack.qlm_backend import make_qpu  # noqa: E402
from qhack.qubo import QUBO  # noqa: E402

import config as C  # noqa: E402

_AER = None
_QPU = {}


def qiskit_state(qubo: QUBO, hb, n_trot: int = 3, T: float = 1.0) -> np.ndarray:
    """BF-DCQO state with Qiskit Aer: the gate sequence of qhack.qlm_backend._bf_circuit.
    Variable i sits on Qiskit qubit n-1-i, so the state index keeps var 0 = MSB."""
    global _AER
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    n = qubo.n
    hb = _bf._check_hb(hb, n)
    qc = QuantumCircuit(n)

    def q(i):
        return n - 1 - i

    for i, th in enumerate(_bf.start_angles(hb)):
        qc.ry(float(th), q(i))
    for key, phi in _bf.trotter_terms(qubo, hb, n_trot, T):
        phi = float(phi)
        if len(key) == 1:
            (i, p), = key
            getattr(qc, "r" + p.lower())(phi, q(i))
            continue
        (i, a), (j, b) = key
        y = None if (a, b) == ("Z", "Z") else (i if a == "Y" else j)
        if y is not None:
            qc.rx(np.pi / 2, q(y))
        qc.cx(q(i), q(j))
        qc.rz(phi, q(j))
        qc.cx(q(i), q(j))
        if y is not None:
            qc.rx(-np.pi / 2, q(y))
    qc.save_statevector()
    if _AER is None:
        _AER = AerSimulator(method="statevector")
    return np.asarray(_AER.run(qc).result().get_statevector(), dtype=complex)


def qlm_state(qubo: QUBO, hb) -> np.ndarray:
    n = qubo.n
    if n not in _QPU:
        _QPU[n] = make_qpu(n_qubits=n)
    return qlm_state_raw(qubo, hb, qpu=_QPU[n])


BACKENDS = {"ket": ket_state, "qlm": qlm_state, "qiskit": qiskit_state}


def restrict(q: QUBO, keep) -> QUBO:
    """Sub-QUBO on the variables `keep`, all others fixed at 0."""
    pos = {v: k for k, v in enumerate(keep)}
    out = QUBO(len(keep))
    for i, v in q.linear.items():
        if i in pos:
            out.add_linear(pos[i], float(v))
    for (i, j), v in q.quadratic.items():
        if i in pos and j in pos:
            a, b = sorted((pos[i], pos[j]))
            out.add_quadratic(a, b, float(v))
    return out


def connected(inst, n, start=0):
    nb = {}
    for i, j in inst.edges:
        nb.setdefault(i, []).append(j)
        nb.setdefault(j, []).append(i)
    order, seen = [start], {start}
    k = 0
    while len(order) < n:
        for v in sorted(nb.get(order[k], [])):
            if v not in seen and len(order) < n:
                seen.add(v)
                order.append(v)
        k += 1
    return order


def append(path: Path, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(row, flush=True)


def job_timing(b, Instance, data, out):
    medium = Instance.load(f"{data}/amazon/medium")
    large = Instance.load(f"{data}/amazon/large")
    cases = [("small", 12, b.model(Instance.load(f"{data}/amazon/small"), 1.0)),
             ("medium sub", 16, restrict(b.model(medium, 1.58), list(range(16)))),
             ("medium", 20, b.model(medium, 1.58))]
    big = b.model(large, 1.0)
    cases.append(("large chunk", 22, restrict(big, connected(large, 22))))
    for label, n, q in cases:
        hb = np.random.default_rng(n).normal(size=n) * 0.5
        ref = None
        for name in ("ket", "qlm", "qiskit"):
            times = []
            for _ in range(3):
                t = time.perf_counter()
                psi = BACKENDS[name](q, hb)
                times.append(time.perf_counter() - t)
            psi = psi / np.linalg.norm(psi)
            ref = psi if name == "ket" else ref
            fid = float(abs(np.vdot(ref, psi)) ** 2)
            append(out, dict(case=label, n=n, backend=name,
                             seconds_median=round(float(np.median(times)), 3),
                             seconds_min=round(min(times), 3), fidelity_vs_ket=round(fid, 10),
                             couplings=len(q.quadratic)))


def metropolis_hard(inst, q0, seed, restarts=C.SA_RESTARTS["restarts"],
                    sweeps=C.SA_RESTARTS["sweeps"]):
    """SA restarts with the budget as a hard constraint (as scripts/quantum_compare.py)."""
    n = inst.N
    rng = np.random.default_rng(seed)
    a = np.zeros(n)
    W = np.zeros((n, n))
    for i, v in q0.linear.items():
        a[i] += v
    for (i, j), v in q0.quadratic.items():
        W[i, j] += v
        W[j, i] += v
    xs = np.zeros((restarts, n))
    cost = xs @ inst.c
    scale = max(np.abs(a).max(), np.abs(W).max())
    for T in np.geomspace(scale, scale * 1e-2, sweeps):
        for i in rng.permutation(n):
            d = 1 - 2 * xs[:, i]
            dE = d * (a[i] + xs @ W[i])
            acc = rng.random(restarts) < np.exp(np.minimum(0.0, -dE / T))
            acc &= cost + d * inst.c[i] <= inst.B + 1e-9
            xs[acc, i] += d[acc]
            cost[acc] += d[acc] * inst.c[i]
    keys = (xs @ (2 ** np.arange(n - 1, -1, -1))).astype(np.int64)
    return np.bincount(keys, minlength=2**n) / restarts


def job_solve(b, Instance, data, out, seeds):
    for tier in ("small", "medium"):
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

        def row(solver, seed, prob, secs, best_key=None, tier=tier, n=n, kstar=kstar, near=near,
                feas=feas, **extra):
            append(out, dict(tier=tier, n=n, solver=solver, seed=seed, p_opt=float(prob[kstar]),
                             p_near=float(prob[near].sum()), p_feas=float(prob[feas].sum()),
                             best_is_opt=None if best_key is None else bool(best_key == kstar),
                             seconds=round(secs, 1), **extra))

        for seed in seeds:
            t = time.perf_counter()
            row("SA, budget enforced (10k restarts)", seed, metropolis_hard(inst, q0, seed),
                time.perf_counter() - t)
            for name, fn in BACKENDS.items():
                probs = []

                def sample(hb, rng, fn=fn, probs=probs, q=q, n=n):
                    p = np.abs(fn(q, hb)) ** 2
                    p = p / p.sum()
                    probs.append(p)
                    draws = rng.choice(2**n, size=1000, p=p)
                    ks, cs = np.unique(draws, return_counts=True)
                    return {int(k): int(c) for k, c in zip(ks, cs, strict=True)}

                t = time.perf_counter()
                tk = C.BF_TOOLKIT
                r = _bf.bf_loop(q, sample, tk["n_iter"], tk["cvar_alpha"], tk["kappa"],
                                tk["signed_final"], seed, None)
                secs = time.perf_counter() - t
                keys = [k for c in r.all_counts for k in c if feas[k]]
                best = min(keys, key=lambda k: e0[k]) if keys else None
                row(f"BF-DCQO [{name}]", seed, np.mean(probs, axis=0), secs, best,
                    last_iter_p_near=float(probs[-1][near].sum()))


def main():
    job, conserv, data = sys.argv[1:4]
    seeds = [int(s) for s in sys.argv[4:]] or [0, 1, 2]
    sys.argv = [sys.argv[0], conserv, data, "unused"]
    sys.path.insert(0, conserv)
    import ch4_bfdcqo_bench as b
    from conserv import Instance

    (ROOT / "results").mkdir(exist_ok=True)
    if job == "timing":
        job_timing(b, Instance, data, ROOT / "results/olp_timing.csv")
    else:
        job_solve(b, Instance, data, ROOT / "results/olp_solve.csv", seeds)


if __name__ == "__main__":
    main()
