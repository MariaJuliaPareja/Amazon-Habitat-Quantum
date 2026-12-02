"""
Bias-field digitized counterdiabatic quantum optimization (BF-DCQO) on Ket.

References
----------
- Cadavid et al., "Bias-field digitized counterdiabatic quantum optimization",
  arXiv:2405.13898 (2024).
- Hegade et al., "Shortcuts to adiabaticity in digitized adiabatic quantum
  computing", Phys. Rev. Applied 15, 024038 (2021)  (first-order nested commutator).
- Montanez-Barrera et al., "Unbalanced penalization", arXiv:2211.13914 (2023).

What this file does
-------------------
Given a QUBO  E(x) = x^T S x + lin . x   over k binary variables and a budget
cost . x <= B, it

1. adds the budget as an *unbalanced penalty* (no slack qubits);
2. maps the QUBO to Ising  H_f = sum h_i Z_i + sum J_ij Z_i Z_j   (x = (1 - Z)/2);
3. builds the initial Hamiltonian  H_i = -sum (h_x X_i + h^b_i Z_i), whose
   ground state is a product of RY rotations tilted by the bias field h^b;
4. evolves with the first-order counterdiabatic term
       A(lambda) = i alpha(lambda) [H_i, H_f]
   with alpha(lambda) from the variational principle (computed exactly with
   Pauli algebra, see `_alpha_coeffs`), in the impulse regime (CD terms only)
   or with the adiabatic terms too (`impulse=False`);
5. samples, keeps the best *feasible* plans, sets h^b_i = <Z_i> over them,
   and repeats.  No classical optimizer of circuit parameters is involved.

The function `solve_chunk_bfdcqo(fw, chunk)` is a drop-in replacement for
`FogOfWar.solve_chunk` in `fog_of_war_demo.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from ket import RY, Process, X, Y, Z, evolve, obs, sample

import config as CFG

# ------------------------------------------------------------- Pauli algebra
# A Pauli string is a frozenset of (qubit, 'X'|'Y'|'Z'); a PauliSum is a dict
# {string: complex coefficient}.  Only used to compute alpha(lambda) exactly.
_PROD = {
    ("X", "X"): (1, None), ("Y", "Y"): (1, None), ("Z", "Z"): (1, None),
    ("X", "Y"): (1j, "Z"), ("Y", "Z"): (1j, "X"), ("Z", "X"): (1j, "Y"),
    ("Y", "X"): (-1j, "Z"), ("Z", "Y"): (-1j, "X"), ("X", "Z"): (-1j, "Y"),
}


def _mul_strings(a: dict, b: dict):
    phase, out = 1, dict(a)
    for q, pb in b.items():
        pa = out.get(q)
        if pa is None:
            out[q] = pb
            continue
        ph, res = _PROD[(pa, pb)]
        phase *= ph
        if res is None:
            del out[q]
        else:
            out[q] = res
    return phase, out


def _commutator(A: dict, B: dict) -> dict:
    """[A, B] for PauliSums given as {tuple(sorted items): coef}."""
    out: dict = {}
    for sa, ca in A.items():
        da = dict(sa)
        for sb, cb in B.items():
            p1, s1 = _mul_strings(da, dict(sb))
            p2, _ = _mul_strings(dict(sb), da)
            c = ca * cb * (p1 - p2)
            if c != 0:
                key = tuple(sorted(s1.items()))
                out[key] = out.get(key, 0) + c
    return {k: v for k, v in out.items() if abs(v) > 1e-12}


def _norm2(A: dict) -> float:
    return float(sum(abs(c) ** 2 for c in A.values()))


def _dot(A: dict, B: dict) -> float:
    return float(sum((A[k] * np.conj(B[k])).real for k in A.keys() & B.keys()))


# ------------------------------------------------------------- QUBO -> Ising
def qubo_to_ising(S: np.ndarray, lin: np.ndarray):
    """x^T S x + lin.x  ->  sum h_i Z_i + sum_{i<j} J_ij Z_i Z_j + const."""
    S = (S + S.T) / 2
    k = len(lin)
    d = np.diag(S).copy()
    off = S - np.diag(d)
    h = -(d + lin) / 2 - off.sum(1) / 2
    # x_i x_j = (1 - Z_i - Z_j + Z_i Z_j) / 4 and each pair appears twice in x^T S x
    J = np.triu(off, 1) * 0.5
    const = d.sum() / 2 + lin.sum() / 2 + off.sum() / 4
    return h, J, const


def budget_penalty(cost: np.ndarray, B: float, l1: float, l2: float, scale: float):
    """Unbalanced penalty  -l1 g + l2 g^2,  g = (B - cost.x) / scale  (>= 0 when feasible).
    Returns (S_pen, lin_pen) such that the penalty = x^T S_pen x + lin_pen . x + const."""
    c = cost / scale
    b = B / scale
    # -l1 (b - c.x) + l2 (b - c.x)^2 = l2 (c.x)^2 + (l1 - 2 l2 b) c.x + const
    S_pen = l2 * np.outer(c, c)
    lin_pen = (l1 - 2 * l2 * b) * c
    return S_pen, lin_pen


# ------------------------------------------------------------- BF-DCQO core
@dataclass
class BFDCQOResult:
    x: np.ndarray                 # best feasible plan (bool)
    energy: float                 # true objective (without penalty)
    history: list = field(default_factory=list)   # best energy after each iteration
    bias: np.ndarray | None = None


def _alpha_coeffs(h, J, hx, hb):
    """alpha(lambda) = -||C||^2 / ||[C, H(lambda)]||^2, C = [H_i, H_f].
    ||[C,H]||^2 = (1-l)^2 a + 2 l (1-l) b + l^2 c  ->  return (C, ||C||^2, a, b, c)."""
    k = len(h)
    Hi = {}
    for i in range(k):
        Hi[((i, "X"),)] = -hx
        if hb[i] != 0:
            Hi[((i, "Z"),)] = -hb[i]
    Hf = {((i, "Z"),): h[i] for i in range(k) if h[i] != 0}
    for i, j in zip(*np.nonzero(J)):
        Hf[((int(i), "Z"), (int(j), "Z"))] = J[i, j]
    C = _commutator(Hi, Hf)
    K1, K2 = _commutator(C, Hi), _commutator(C, Hf)
    return C, _norm2(C), _norm2(K1), _dot(K1, K2), _norm2(K2)


def bf_dcqo(S, lin, cost, B, x0=None, *,
            n_iter=4, n_steps=3, T=1.0, shots=4000, top=0.1,
            hx=1.0, warm=0.5, impulse=True,
            l1=None, l2=None, seed=None, verbose=False) -> BFDCQOResult:
    """Minimise x^T S x + lin.x  s.t.  cost.x <= B  with BF-DCQO on Ket."""
    rng = np.random.default_rng(seed)
    k = len(lin)
    S = (S + S.T) / 2

    def true_E(Xb):
        return np.einsum("ij,jk,ik->i", Xb, S, Xb) + Xb @ lin

    # ---- penalised QUBO -> normalised Ising
    obj_scale = max(np.abs(S).max(), np.abs(lin).max(), 1e-12)
    scale = max(cost.mean(), 1e-12)
    l1 = CFG.BF_PROJECT_PENALTY["l1"] * obj_scale if l1 is None else l1
    l2 = CFG.BF_PROJECT_PENALTY["l2"] * obj_scale if l2 is None else l2
    Sp, lp = budget_penalty(cost, B, l1, l2, scale)
    h, J, _ = qubo_to_ising(S + Sp, lin + lp)
    norm = max(np.abs(h).max(), np.abs(J).max(), 1e-12)
    h, J = h / norm, J / norm

    # ---- initial bias (warm start from current plan)
    hb = np.zeros(k) if x0 is None else warm * (1 - 2 * np.asarray(x0, float))

    best_x = None if x0 is None else np.asarray(x0, bool).copy()
    best_E = np.inf
    if best_x is not None and cost @ best_x <= B + 1e-6:
        best_E = float(true_E(best_x[None].astype(float))[0])
    history = []

    pairs = [(int(i), int(j)) for i, j in zip(*np.nonzero(J))]
    for it in range(n_iter):
        C, nC, a, b, c = _alpha_coeffs(h, J, hx, hb)

        p = Process(simulator="dense", num_qubits=k)
        q = p.alloc(k)
        for i in range(k):  # ground state of -(hx X + hb Z)
            RY(math.atan2(hx, hb[i]), q[i])

        dt = T / n_steps
        for s in range(n_steps):
            t = (s + 0.5) * dt
            lam = math.sin(math.pi * t / (2 * T)) ** 2
            dlam = math.pi / (2 * T) * math.sin(math.pi * t / T)
            den = (1 - lam) ** 2 * a + 2 * lam * (1 - lam) * b + lam ** 2 * c
            alpha = -nC / den if den > 0 else 0.0
            if not impulse:
                with obs():
                    Had = sum(dt * (-(1 - lam) * hx) * X(q[i]) for i in range(k))
                    Had = Had + sum(dt * (-(1 - lam) * hb[i] + lam * h[i]) * Z(q[i])
                                    for i in range(k))
                    Had = Had + sum(dt * lam * J[i, j] * Z(q[i]) * Z(q[j]) for i, j in pairs)
                evolve(Had)
            # A = i alpha C ; C has purely imaginary coefficients -> A is Hermitian
            with obs():
                terms = []
                for key, coef in C.items():
                    w = float((1j * alpha * coef).real) * dlam * dt
                    if abs(w) < 1e-12:
                        continue
                    op = None
                    for qi, P in key:
                        g = {"X": X, "Y": Y, "Z": Z}[P](q[qi])
                        op = g if op is None else op * g
                    terms.append(w * op)
                Acd = sum(terms[1:], terms[0])
            evolve(Acd)

        res = sample(q, shots=shots).get()
        states = np.array(list(res.keys()), dtype=np.int64)
        counts = np.array(list(res.values()), dtype=float)
        Xb = ((states[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(float)  # q[0] = MSB
        E = true_E(Xb)
        feas = Xb @ cost <= B + 1e-6
        if feas.any():
            fi = np.flatnonzero(feas)
            j = fi[np.argmin(E[fi])]
            if E[j] < best_E:
                best_E, best_x = float(E[j]), Xb[j].astype(bool)
            # bias update: <Z_i> over the best `top` fraction (by shots) of feasible samples
            order = fi[np.argsort(E[fi])]
            cum = np.cumsum(counts[order])
            sel = order[: max(1, int(np.searchsorted(cum, top * cum[-1])) + 1)]
            w = counts[sel] / counts[sel].sum()
            hb = w @ (1 - 2 * Xb[sel])
        history.append(best_E)
        if verbose:
            print(f"  iter {it + 1}: best E = {best_E:.5f}  feasible shots "
                  f"{counts[feas].sum() / counts.sum():.0%}  alpha~{alpha:.3g}")

    if best_x is None:  # nothing feasible ever: return the empty plan
        best_x = np.zeros(k, bool)
        best_E = 0.0
    return BFDCQOResult(best_x, best_E, history, hb)


# ------------------------------------------------------------- fog-of-war hook
def chunk_problem(fw, chunk):
    """Sub-QUBO of a chunk with the rest of the map as local fields (the HUD)."""
    c = np.array(chunk)
    others = np.setdiff1d(np.arange(fw.n), c)
    xo = fw.x[others].astype(float)
    B_rest = fw.B - fw.cost[others] @ xo
    if fw.cap is not None:
        held = fw.cost[c] @ fw.x[c]
        free_money = fw.B - fw.cost @ fw.x
        B_rest = min(B_rest, held + fw.cap * free_money)
    S = fw.S[np.ix_(c, c)]
    lin = 2 * fw.S[np.ix_(c, others)] @ xo
    return S, lin, fw.cost[c], B_rest, fw.x[c]


def solve_chunk_bfdcqo(fw, chunk, **kw):
    S, lin, cost, B, x0 = chunk_problem(fw, chunk)
    r = bf_dcqo(S, lin, cost, B, x0=x0, **kw)
    new = fw.x.copy()
    new[np.array(chunk)] = r.x
    return new
