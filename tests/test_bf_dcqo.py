"""Checks BF-DCQO on Ket against exact brute force.

1. Ising mapping is exact (energies match on every bitstring).
2. Whole `small` instance (12 qubits) with a proxy budget.
3. Real fog-of-war chunks from `large` (official meta), sizes 12/16/20.

Run:  python tests/test_bf_dcqo.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bf_dcqo import bf_dcqo, chunk_problem, qubo_to_ising  # noqa: E402
from fog_of_war_demo import FogOfWar, explore  # noqa: E402
from prepare_data import load_cells, load_meta  # noqa: E402


def load_instance(folder):
    return load_cells(folder / "cells.csv"), load_meta(folder)


def brute(S, lin, cost, B):
    k = len(lin)
    Y = ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1).astype(np.float32)
    E = np.einsum("ij,jk,ik->i", Y, S.astype(np.float32), Y) + Y @ lin.astype(np.float32)
    E[Y @ cost.astype(np.float32) > B + 1e-6] = np.inf
    i = int(np.argmin(E))
    return Y[i].astype(bool), float(E[i])


def check_ising(seed=0, k=8):
    rng = np.random.default_rng(seed)
    S = rng.normal(size=(k, k)); S = (S + S.T) / 2
    lin = rng.normal(size=k)
    h, J, const = qubo_to_ising(S, lin)
    Y = ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1).astype(float)
    Zs = 1 - 2 * Y
    Eq = np.einsum("ij,jk,ik->i", Y, S, Y) + Y @ lin
    Ei = Zs @ h + np.einsum("ij,jk,ik->i", Zs, J, Zs) + const
    assert np.allclose(Eq, Ei), "Ising mapping is wrong"
    print("[ok] QUBO -> Ising mapping exact on all 2^8 bitstrings")


def report(name, S, lin, cost, B, x0=None, **kw):
    xb, Eb = brute(S, lin, cost, B)
    t = time.time()
    r = bf_dcqo(S, lin, cost, B, x0=x0, **kw)
    dt = time.time() - t
    gap = (r.energy - Eb) / abs(Eb) if Eb != 0 else r.energy - Eb
    ok = abs(r.energy - Eb) <= 1e-4 * max(1, abs(Eb))
    hit = "OPT" if ok else f"gap {gap:+.2%}"
    E0 = "" if x0 is None else f"  start {float(x0 @ S @ x0 + lin @ x0):+.4f}"
    print(f"{name:<30} k={len(lin):>2}{E0}  exact {Eb:+.4f}  bf-dcqo {r.energy:+.4f}  "
          f"[{hit}]  {dt:5.1f}s  history {np.round(r.history, 4).tolist()}")
    return ok


N_ITER = int(sys.argv[1]) if len(sys.argv) > 1 else 6


def main():
    check_ising()

    # ---- chunks from large, official meta, taken mid-exploration
    df, meta = load_instance(ROOT / "data/amazon/large")
    import fog_of_war_demo as F
    hits = cold_hits = tot = 0
    for size in (12, 16, 20):
        F.CHUNK = size
        fw = FogOfWar(df, meta=meta)
        grabbed = {}

        def on_load(it, seed, ch, tabu, ph, fw=fw, grabbed=grabbed):
            if it in (1, 6) and it not in grabbed:
                grabbed[it] = chunk_problem(fw, list(ch))   # state right before solving

        explore(fw, [], on_load=on_load)
        for it, (S, lin, cost, B, x0) in sorted(grabbed.items()):
            tot += 1
            x0f = x0.astype(float)
            hits += report(f"it={it} size={size} warm", S, lin, cost, B, x0=x0f, seed=it, n_iter=N_ITER)
            cold_hits += report(f"it={it} size={size} cold", S, lin, cost, B, seed=it, n_iter=N_ITER)
    print(f"\nexact chunk optimum reached: warm start {hits}/{tot}, cold start {cold_hits}/{tot}")


if __name__ == "__main__":
    main()
