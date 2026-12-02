"""Large instance (200 free cells): Fog-of-War with four chunk solvers, plus a global classical SA.

Rows (one per run) go to results/large_benchmark.csv:
- exact:   Fog-of-War, each chunk solved by brute force (deterministic, 1 run).
- bfdcqo:  Fog-of-War, each chunk solved by src/bf_dcqo.py (6 iterations x 4000 shots). Ket's
           sampler ignores the seed, so runs differ; we report several.
- null:    Fog-of-War, same loop, same warm start, same penalty, same bias-field update and the
           same number of samples as bfdcqo, but samples are drawn from the start state of the
           circuit (independent bits, P(x_i = 1) = sin^2(theta_i / 2)) with no counterdiabatic
           evolution. If bfdcqo does not beat this, the circuit adds nothing.
- sa:      simulated annealing on all 200 cells at once, budget as a hard constraint (moves that
           overspend are rejected), same objective. Classical baseline, no chunking.
All runs use the official meta.json and FogOfWar's objective (weights from src/config.py).

usage: python -I scripts/large_benchmark.py <solver> <runs> [out_csv]
       <runs> is a count N (runs 0..N-1) or a range a:b (runs a..b-1)
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402
import fog_of_war_demo as F  # noqa: E402
from bf_dcqo import chunk_problem, solve_chunk_bfdcqo  # noqa: E402
from prepare_data import load_cells  # noqa: E402

BF_KW = C.BF_PROJECT  # as fog_of_war_demo --solver bfdcqo


def bf_null(S, lin, cost, B, x0, seed, n_iter=BF_KW["n_iter"], shots=BF_KW["shots"],
            top=BF_KW["top"], hx=BF_KW["hx"], warm=BF_KW["warm"]):
    """bf_dcqo's loop with the circuit replaced by sampling its start state (no CD evolution)."""
    rng = np.random.default_rng(seed)
    S = (S + S.T) / 2

    def true_E(Xb):
        return np.einsum("ij,jk,ik->i", Xb, S, Xb) + Xb @ lin

    hb =warm * (1 - 2 * np.asarray(x0, float))
    best_x = np.asarray(x0, bool).copy()
    best_E = float(true_E(best_x[None].astype(float))[0]) if cost @ best_x <= B + 1e-6 else np.inf
    for _ in range(n_iter):
        theta = np.arctan2(hx, hb)
        p1 = np.sin(theta / 2) ** 2
        Xs = (rng.random((shots, len(lin))) < p1).astype(float)
        Xb, counts = np.unique(Xs, axis=0, return_counts=True)
        counts = counts.astype(float)
        E = true_E(Xb)
        feas = Xb @ cost <= B + 1e-6
        if feas.any():
            fi = np.flatnonzero(feas)
            j = fi[np.argmin(E[fi])]
            if E[j] < best_E:
                best_E, best_x = float(E[j]), Xb[j].astype(bool)
            order = fi[np.argsort(E[fi])]
            cum = np.cumsum(counts[order])
            sel = order[: max(1, int(np.searchsorted(cum, top * cum[-1])) + 1)]
            w = counts[sel] / counts[sel].sum()
            hb = w @ (1 - 2 * Xb[sel])
    return best_x


def global_sa(fw, seed, sweeps=C.SA_WHOLE_MAP_SWEEPS):
    """Metropolis on all cells, hard budget, geometric cooling, start empty. Moves: flip one cell,
    or swap a chosen cell for an unchosen one (at full budget, single flips alone get stuck)."""
    rng = np.random.default_rng(seed)
    S, cost, B = fw.S, fw.cost, fw.B
    n = fw.n
    x = np.zeros(n)
    field = np.zeros(n)  # S @ x
    spent = 0.0
    diag = np.diag(S)
    T0, T1 = 0.05, 1e-4
    E = fw.energy(x.astype(bool))
    best_x, best_E = x.copy(), E

    def accept(dE, T):
        return dE <= 0 or rng.random() < math.exp(-dE / T)

    for s in range(sweeps):
        T = T0 * (T1 / T0) ** (s / (sweeps - 1))
        for i in rng.permutation(n):
            if rng.random() < 0.5:  # single flip
                d = 1 - 2 * x[i]
                if spent + d * cost[i] > B + 1e-6:
                    continue
                dE = d * (diag[i] + 2 * (field[i] - diag[i] * x[i]))
                if not accept(dE, T):
                    continue
                x[i] += d
                field += d * S[:, i]
                spent += d * cost[i]
            else:  # swap: i in, j out (or the reverse)
                on, off = np.flatnonzero(x), np.flatnonzero(x == 0)
                if len(on) == 0:
                    continue
                o = on[rng.integers(len(on))] if x[i] == 0 else i
                a = i if x[i] == 0 else off[rng.integers(len(off))]
                if spent - cost[o] + cost[a] > B + 1e-6:
                    continue
                dE = -(2 * field[o] - diag[o]) + diag[a] + 2 * (field[a] - S[a, o])
                if not accept(dE, T):
                    continue
                x[o], x[a] = 0.0, 1.0
                field += S[:, a] - S[:, o]
                spent += cost[a] - cost[o]
            E += dE
            if E < best_E - 1e-12:
                best_E, best_x = E, x.copy()
    assert abs(fw.energy(best_x.astype(bool)) - best_E) < 1e-8, "energy tracking drifted"
    return best_x.astype(bool)


def describe(fw, x):
    """Split H into coverage and connectivity, count blocks and isolated pieces."""
    df = fw.df
    sel = {fw.free[i] for i in np.flatnonzero(x)}
    edges = sum(a in sel and b in sel for a, b in fw.g["free_edges"])
    links = sum(p for c, p in fw.g["protected_neighbors"].items() if c in sel)
    H = fw.energy(x)
    link_term = -fw.beta * edges - fw.gamma * links
    seen, blocks, isolated = set(), 0, 0
    for c in sel:
        if c in seen:
            continue
        stack, comp = [c], []
        seen.add(c)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in df.at[u, "neighbors"]:
                if v in sel and v not in seen:
                    seen.add(v)
                    stack.append(v)
        blocks += 1
        isolated += not any(fw.g["protected_neighbors"].get(u, 0) > 0 for u in comp)
    old, fw.x = fw.x, x
    cov = fw.coverage()
    fw.x = old
    return dict(H=round(H, 5), coverage_term=round(H - link_term, 5),
                connectivity_term=round(link_term, 5), adjacent_pairs=edges,
                links_to_reserves=links, blocks=blocks, isolated_blocks=isolated,
                cells=int(x.sum()), budget_used=round(float(fw.cost @ x / fw.B), 4),
                **{f"{h}_pct_target": round(100 * v, 1) for h, v in cov.items()})


def main():
    solver, spec = sys.argv[1], sys.argv[2]
    a, b = (int(v) for v in spec.split(":")) if ":" in spec else (0, int(spec))
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "results/large_benchmark.csv"
    df = load_cells(ROOT / "data/amazon/large/cells.csv")
    meta = json.loads((ROOT / "data/amazon/large/meta.json").read_text())
    for run in range(a, b):
        fw = F.FogOfWar(df, meta)
        calls = iter(range(10**6))
        if solver == "bfdcqo":
            fw.solve_chunk = lambda ch, fw=fw, run=run, calls=calls: solve_chunk_bfdcqo(
                fw, ch, seed=run * 1000 + next(calls), **BF_KW)
        elif solver == "null":
            def null_chunk(ch, fw=fw, run=run, calls=calls):
                S, lin, cost, B, x0 = chunk_problem(fw, ch)
                new = fw.x.copy()
                new[np.array(ch)] = bf_null(S, lin, cost, B, x0, seed=run * 1000 + next(calls))
                return new
            fw.solve_chunk = null_chunk
        t = time.perf_counter()
        if solver == "sa":
            x, chunks = global_sa(fw, seed=run), 0
        else:
            energies = [fw.energy()]
            F.explore(fw, energies)
            x, chunks = fw.x.copy(), len(energies) - 1
        row = dict(solver=solver, run=run, chunks=chunks,
                   seconds=round(time.perf_counter() - t, 1), **describe(fw, x))
        print(row, flush=True)
        new = not out.exists()
        with open(out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)


if __name__ == "__main__":
    main()
