"""BF-DCQO on HUBO encodings of Ch4 (scratch; dense numpy statevector, any Pauli-Z order).

Encoding E_p(x) = E0(x) + mu_p (cost(x)/B)^p, mu_p = smallest grid mu whose optimum is feasible
(same rule as before). p = 1, 2: QUBO; p = 3, 4: HUBO. The Ising form comes from the exact
Walsh-Hadamard transform of the energy table (all Z-strings up to degree p). BF-DCQO as in spec 05:
h^x = -1, impulse regime, first-order CD (O1 = [H_i, H_f] for any order, S95), alpha1 =
-Gamma1/Gamma2 from the toolkit's Pauli algebra, n_trot = 3, t_k = k dt, T = 1, S95 bias rule
(alpha = 0.02, signed final step x 5), 10 iterations. Term order within a step: by degree, qubits,
position of Y (for p = 1 this is the toolkit's order; checked against Ket below).
Controls: Metropolis restarts on the same E_p (10,000 restarts, 30 sweeps), and on the hard budget.
Metric: P(exact constrained optimum) per shot, mean over the 10 iteration distributions (as before).

usage: python -I hubo_bfdcqo.py <old_scripts> <conserv> <data> <tier> <out_csv> [seeds...]
"""

import csv
import math
import sys
import time

import numpy as np

old_scripts, conserv, data, tier, out = sys.argv[1:6]
seeds = [int(s) for s in sys.argv[6:]] or [0, 1, 2]
sys.argv = [sys.argv[0], conserv, data, "unused"]
sys.path.insert(0, old_scripts)
sys.path.insert(0, conserv)
import ch4_bfdcqo_bench as b  # noqa: E402
from conserv import Instance  # noqa: E402

from qhack import bfdcqo as B  # noqa: E402
from qhack.ket_backend import bf_dcqo_state  # noqa: E402

inst = Instance.load(f"{data}/amazon/{tier}")
n = inst.N
N = 2**n
X = b.all_x(n)
S = 1 - 2 * X.astype(np.int8)  # spins, var 0 = MSB
cost = X @ inst.c / inst.B
feas = cost <= 1 + 1e-9
q0 = b.model(inst, 0.0)
e0 = b.energies(q0, X)
kstar = int(np.flatnonzero(feas)[np.argmin(e0[feas])])
opt = e0[kstar]
near = feas & (e0 <= opt + 0.01 * abs(opt))
grid = np.geomspace(0.001, 1000, 121)


def wht(v):
    """Walsh-Hadamard: w[S] = 2^-n sum_x v(x) prod_{i in S} s_i, S as an n-bit mask (MSB = var 0)."""
    w = v.astype(float).copy()
    h = 1
    while h < len(w):
        w = w.reshape(-1, 2, h)
        w = np.stack([w[:, 0] + w[:, 1], w[:, 0] - w[:, 1]], axis=1).reshape(-1)
        h *= 2
    return w / len(w)


def ising_terms(table):
    """{key: coef} with key = tuple((q, 'Z'), ...), constant dropped, |coef| < 1e-12 dropped."""
    w = wht(table)
    out = {}
    for m in np.flatnonzero(np.abs(w) > 1e-12):
        if m == 0:
            continue
        qs = [i for i in range(n) if (m >> (n - 1 - i)) & 1]
        out[tuple((q, "Z") for q in qs)] = float(w[m])
    return out


def check_ising(terms, table):
    e = np.zeros(N)
    for key, c in terms.items():
        e += c * np.prod(S[:, [q for q, _ in key]], axis=1)
    d = table - e
    return np.ptp(d) < 1e-9


def order_key(item):
    key = item[0]
    qs = tuple(q for q, _ in key)
    ypos = next(k for k, (_, p) in enumerate(key) if p == "Y")
    return (len(key), qs, ypos)


def apply_pauli_rot(psi, key, theta):
    """exp(-i theta P) psi for a Pauli string with one Y and Zs (CD strings of this problem)."""
    flip = 0
    phase = np.ones(N, dtype=complex)
    for q, p in key:
        bit = n - 1 - q
        xb = (np.arange(N) >> bit) & 1
        if p == "Z":
            phase *= 1 - 2 * xb
        elif p == "Y":
            flip |= 1 << bit
            phase *= np.where(xb == 0, 1j, -1j)
        else:
            raise ValueError(p)
    pp = np.empty_like(psi)
    pp[np.arange(N) ^ flip] = phase * psi
    return math.cos(theta) * psi - 1j * math.sin(theta) * pp


def cd_strings(hf_terms, hb, qq_cache):
    hi = {((i, "X"),): -1.0 for i in range(n)}
    for i in range(n):
        if hb[i] != 0:
            hi[((i, "Z"),)] = -float(hb[i])
    o1 = qq_cache["o1"]
    p = B._commutator(hi, o1)
    g1, pp, qq, pq = B._norm2(o1), B._norm2(p), qq_cache["qq"], B._inner(p, qq_cache["q"]).real
    return o1, (g1, pp, pq, qq)


def state(hf_terms, hb, cache, n_trot=3, T=1.0):
    o1, norms = cd_strings(hf_terms, hb, cache)
    th = np.arctan2(1.0, hb)
    psi = np.array([1.0 + 0j])
    for t_ in th:
        psi = np.kron(psi, [math.cos(t_ / 2), math.sin(t_ / 2)])
    dt = T / n_trot
    items = sorted(((k, v) for k, v in o1.items()), key=order_key)
    for k in range(1, n_trot + 1):
        t = k * dt
        lam, ld = B.schedule(t, T), B.schedule_dot(t, T)
        a = B.alpha1(lam, norms)
        if ld == 0 or a == 0:
            continue
        for key, c in items:  # A = i alpha1 O1; O1 coefficients are imaginary
            coef = (1j * a * c).real
            psi = apply_pauli_rot(psi, key, dt * ld * coef)
    return psi


def two_qubit_cost(o1):
    return sum(2 * (len(k) - 1) for k in o1)


def bf_run(table, hf_terms, seed, cache, n_iter=10, shots=1000, alpha=0.02, kappa=5.0):
    rng = np.random.default_rng(seed)
    hb = np.zeros(n)
    probs = []
    for it in range(n_iter):
        p = np.abs(state(hf_terms, hb, cache)) ** 2
        p /= p.sum()
        probs.append(p)
        draws = rng.choice(N, size=shots, p=p)
        m = max(1, math.ceil(alpha * shots - 1e-9))
        order = np.lexsort((draws, table[draws]))
        sel = draws[order[:m]]
        mean = S[sel].mean(axis=0)
        if it + 1 < n_iter:
            hb = kappa * np.sign(mean) if it + 1 == n_iter - 1 else mean
    return probs


def metropolis(table, hard, seed, restarts=10_000, sweeps=30):
    rng = np.random.default_rng(seed)
    keys = np.zeros(restarts, dtype=np.int64) if hard else rng.integers(0, N, restarts)
    scale = np.ptp(table[feas]) if hard else np.ptp(table)
    for T in np.geomspace(scale / 10, scale * 1e-4, sweeps):
        for i in rng.permutation(n):
            new = keys ^ (1 << (n - 1 - i))
            dE = table[new] - table[keys]
            acc = rng.random(restarts) < np.exp(np.minimum(0.0, -dE / T))
            if hard:
                acc &= feas[new]
            keys = np.where(acc, new, keys)
    return np.bincount(keys, minlength=N) / restarts


rows = []


def report(**r):
    rows.append(r)
    print("  " + "  ".join(f"{k}={v:.3e}" if isinstance(v, float) else f"{k}={v}"
                            for k, v in r.items()), flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


print(f"{tier}: n={n}", flush=True)
for p in (1, 2, 3, 4):
    mu = next(m for m in grid if feas[np.argmin(e0 + m * cost**p)])
    table = e0 + mu * cost**p
    terms = ising_terms(table)
    assert check_ising(terms, table)
    scale = max(abs(v) for v in terms.values())
    hf = {k: v / scale for k, v in terms.items()}
    t0 = time.perf_counter()
    hi0 = {((i, "X"),): -1.0 for i in range(n)}
    o1 = B._commutator(hi0, hf)
    qm = B._commutator(hf, o1)
    cache = {"o1": o1, "q": qm, "qq": B._norm2(qm)}
    tcd = time.perf_counter() - t0
    deg = max(len(k) for k in terms)
    if p == 1:  # validate the dense simulator against the toolkit's Ket BF-DCQO
        from qhack.qubo import QUBO

        qq_ = b.model(inst, mu)
        hb_t = np.random.default_rng(5).normal(size=n) * 0.5
        ket = bf_dcqo_state(qq_, hb_t)
        mine = state(hf, hb_t, cache)
        fid = abs(np.vdot(mine, ket)) ** 2 / (np.vdot(mine, mine).real)
        print(f"  check vs Ket (p=1, random bias): fidelity {fid:.8f}", flush=True)
        assert isinstance(qq_, QUBO)
    rank = int((table < table[kstar]).sum())
    for seed in seeds:
        t0 = time.perf_counter()
        probs = bf_run(table, hf, seed, cache)
        avg = np.mean(probs, axis=0)
        sa = metropolis(table, False, seed)
        report(tier=tier, p=p, seed=seed, degree=deg, n_terms=len(terms), mu=float(mu),
               rank_opt=rank, cd_two_qubit_gates=2 * two_qubit_cost(o1),
               bf_p_opt=float(avg[kstar]), bf_last_p_opt=float(probs[-1][kstar]),
               bf_p_near=float(avg[near].sum()), bf_p_feas=float(avg[feas].sum()),
               sa_same_p_opt=float(sa[kstar]), sa_same_p_feas=float(sa[feas].sum()),
               secs=round(time.perf_counter() - t0 + tcd, 1))
for seed in seeds:
    sa = metropolis(e0, True, seed)
    report(tier=tier, p="hard", seed=seed, sa_hard_p_opt=float(sa[kstar]))
