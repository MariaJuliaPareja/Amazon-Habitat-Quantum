"""
Classical references for the habitat-selection problem (same objective as fog of war).

    min  E(x) = sum_h (1 - a_h . x)^2  -  beta sum_{(i,j) in edges} x_i x_j  -  gamma p . x
    s.t. cost . x <= B,   x binary

Methods
-------
1. MILP  (Gurobi, or HiGHS via scipy.optimize.milp, open source)
   - edge products x_i x_j  -> y_ij with  y_ij <= x_i, y_ij <= x_j   (exact, we maximise them)
   - convex coverage term   -> t_h >= tangent cuts of (1 - s)^2, s = a_h . x
     cutting-plane loop: add the tangent at the incumbent's s_h until t_h = (1 - s_h)^2.
   The loop stops with a *certified* optimum (lower bound = upper bound).
2. MIQP  (Gurobi, the quadratic objective as is; the compact convex MIQP with s_h needs a
   full licence because the pip licence caps quadratic models at 200 variables)
3. Simulated annealing, hard budget  (feasibility-preserving moves: add / drop / swap)
4. Simulated annealing on the penalised QUBO  (dwave-samplers, the "D-Wave-style" baseline;
   budget as unbalanced penalty, then a repair step if a sample breaks the budget)
5. Greedy (reference only)

Run:  python src/classical_benchmarks.py data/amazon/large --seeds 10
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fog_of_war_demo import FogOfWar  # noqa: E402
from prepare_data import load_cells, load_meta  # noqa: E402


# ------------------------------------------------------------------ problem
class Problem:
    def __init__(self, folder: Path, beta=0.05, gamma=0.05):
        df, meta = load_cells(folder / "cells.csv"), load_meta(folder)
        fw = FogOfWar(df, meta, beta=beta, gamma=gamma)
        self.S, self.offset = fw.S, fw.offset
        self.cost, self.B, self.n = fw.cost, fw.B, fw.n
        g, free = fw.g, fw.free
        # components (to build MILP / MIQP exactly)
        self.A = []
        for h, t in meta["targets"].items():
            D = t["target_ha"] - t.get("already_protected_ha", 0.0)
            if D <= 0:
                continue
            a = np.minimum(df.loc[free, f"{h}_ha"].to_numpy(float), D) / D
            self.A.append(a)
        self.A = np.array(self.A)
        self.edges = sorted({tuple(sorted((g["qubit_index"][u], g["qubit_index"][v])))
                             for u, v in g["free_edges"]})
        self.lin = np.zeros(self.n)
        for cid, p in g["protected_neighbors"].items():
            self.lin[g["qubit_index"][cid]] -= gamma * p
        self.beta = beta
        # sanity: components reproduce x^T S x + offset
        rng = np.random.default_rng(0)
        for _ in range(5):
            x = rng.integers(0, 2, self.n).astype(float)
            assert abs(self.E(x) - self.E_comp(x)) < 1e-9

    def E(self, x):
        x = np.asarray(x, float)
        return float(x @ self.S @ x + self.offset)

    def E_comp(self, x):
        x = np.asarray(x, float)
        s = self.A @ x
        return float(((1 - s) ** 2).sum()
                     - self.beta * sum(x[i] * x[j] for i, j in self.edges) + self.lin @ x)

    def feasible(self, x):
        return float(self.cost @ np.asarray(x, float)) <= self.B + 1e-6


# ------------------------------------------------------------------ MILP (HiGHS)
def solve_milp(P: Problem, time_limit=600, tol=1e-7, verbose=True):
    from scipy.optimize import LinearConstraint, Bounds, milp
    from scipy.sparse import lil_matrix

    n, m, H = P.n, len(P.edges), len(P.A)
    nv = n + m + H                      # x | y | t
    c = np.concatenate([P.lin, -P.beta * np.ones(m), np.ones(H)])
    integrality = np.concatenate([np.ones(n), np.zeros(m + H)])
    bounds = Bounds(np.zeros(nv), np.concatenate([np.ones(n + m), np.full(H, np.inf)]))

    rows, lo, hi = [], [], []

    def add(coef: dict, lb, ub):
        rows.append(coef); lo.append(lb); hi.append(ub)

    for e, (i, j) in enumerate(P.edges):           # y <= x_i, y <= x_j
        add({n + e: 1, i: -1}, -np.inf, 0)
        add({n + e: 1, j: -1}, -np.inf, 0)
    add({i: P.cost[i] for i in range(n)}, -np.inf, P.B)

    def tangent(h, s0):                              # t_h >= (1-s0)^2 - 2(1-s0)(s - s0)
        k = -2 * (1 - s0)
        coef = {n + m + h: 1.0}
        for i in np.flatnonzero(P.A[h]):
            coef[i] = -k * P.A[h, i]
        add(coef, (1 - s0) ** 2 - k * s0, np.inf)

    for h in range(H):
        for s0 in np.linspace(0, 1.4, 15):
            tangent(h, s0)

    t0, it = time.time(), 0
    while True:
        it += 1
        M = lil_matrix((len(rows), nv))
        for r, coef in enumerate(rows):
            for j, v in coef.items():
                M[r, j] = v
        res = milp(c, constraints=LinearConstraint(M.tocsr(), lo, hi), integrality=integrality,
                   bounds=bounds, options={"time_limit": max(1, time_limit - (time.time() - t0)),
                                           "mip_rel_gap": 0})
        x = np.round(res.x[:n])
        s = P.A @ x
        t = res.x[n + m:]
        viol = (1 - s) ** 2 - t
        lower = res.fun + 0.0          # objective of the relaxation-by-cuts (valid lower bound)
        upper = P.E_comp(x)
        if verbose:
            print(f"  MILP cut round {it}: lower {lower:+.6f}  upper {upper:+.6f}  "
                  f"max cut violation {viol.max():.2e}  status {res.status}")
        if viol.max() <= tol or time.time() - t0 > time_limit:
            break
        for h in np.flatnonzero(viol > tol):
            tangent(h, s[h])
    return dict(x=x.astype(bool), E=upper, lower=lower, time=time.time() - t0,
                certified=bool(res.status == 0 and upper - lower <= 1e-6), rounds=it)


# ------------------------------------------------------------------ MILP (Gurobi)
def solve_milp_gurobi(P: Problem, time_limit=600, tol=1e-7, verbose=True):
    """Same linear model as `solve_milp` (y for edges, tangent cuts for (1-s)^2), in Gurobi.
    Purely linear, so it fits the pip licence (the compact MIQP does not: quadratic models
    are limited to 200 variables there)."""
    import gurobipy as gp
    from gurobipy import GRB
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.MIPGap = 0
    x = m.addMVar(P.n, vtype=GRB.BINARY)
    y = m.addMVar(len(P.edges), lb=0.0, ub=1.0)
    t = m.addMVar(len(P.A), lb=-GRB.INFINITY)
    for e, (i, j) in enumerate(P.edges):
        m.addConstr(y[e] <= x[i]); m.addConstr(y[e] <= x[j])
    m.addConstr(P.cost @ x <= P.B)

    def tangent(h, s0):
        k = -2 * (1 - s0)
        m.addConstr(t[h] >= (1 - s0) ** 2 + k * (P.A[h] @ x - s0))

    for h in range(len(P.A)):
        for s0 in np.linspace(0, 1.4, 15):
            tangent(h, s0)
    m.setObjective(t.sum() - P.beta * y.sum() + P.lin @ x, GRB.MINIMIZE)
    t0, it = time.time(), 0
    while True:
        it += 1
        m.Params.TimeLimit = max(1, time_limit - (time.time() - t0))
        m.optimize()
        xv = np.round(x.X)
        sv = P.A @ xv
        viol = (1 - sv) ** 2 - t.X
        lower, upper = m.ObjBound, P.E_comp(xv)
        if verbose:
            print(f"  Gurobi MILP round {it}: lower {lower:+.6f}  upper {upper:+.6f}  "
                  f"cut violation {viol.max():.2e}  ({time.time() - t0:.1f}s)")
        if viol.max() <= tol or time.time() - t0 > time_limit:
            break
        for h in np.flatnonzero(viol > tol):
            tangent(h, sv[h])
    return dict(x=xv.astype(bool), E=upper, lower=lower, time=time.time() - t0,
                certified=bool(m.Status == GRB.OPTIMAL and upper - lower <= 1e-6), rounds=it)


# ------------------------------------------------------------------ MIQP (Gurobi)
def solve_miqp(P: Problem, time_limit=600, verbose=False, compact=True):
    """compact=True : convex MIQP with auxiliary s_h = a_h.x and y_ij for edges
                      (objective sum (1 - s_h)^2 is convex in the continuous s_h -> strong bounds).
       compact=False: the QUBO written as is (dense x_i x_j products -> weak bounds)."""
    import gurobipy as gp
    from gurobipy import GRB
    m = gp.Model()
    m.Params.OutputFlag = int(verbose)
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = 0
    x = m.addMVar(P.n, vtype=GRB.BINARY)
    obj = gp.QuadExpr()
    if compact:
        s = m.addMVar(len(P.A), lb=0.0)
        m.addConstr(s == P.A @ x)
        y = m.addMVar(len(P.edges), lb=0.0, ub=1.0)
        # y_e <= x_i for every edge at i, aggregated per node (exact for binary x,
        # and keeps the model under the pip licence size limit)
        inc = [[] for _ in range(P.n)]
        for e, (i, j) in enumerate(P.edges):
            inc[i].append(e); inc[j].append(e)
        for i in range(P.n):
            if inc[i]:
                m.addConstr(y[inc[i]].sum() <= len(inc[i]) * x[i])
        for h in range(len(P.A)):
            obj += (1 - s[h]) * (1 - s[h])
        obj += -P.beta * y.sum()
    else:
        for a in P.A:
            sh = a @ x
            obj += (1 - sh) * (1 - sh)
        for i, j in P.edges:
            obj += -P.beta * x[i] * x[j]
    obj += P.lin @ x
    m.setObjective(obj, GRB.MINIMIZE)
    m.addConstr(P.cost @ x <= P.B)
    t0 = time.time()
    m.optimize()
    xv = np.round(x.X).astype(bool)
    return dict(x=xv, E=P.E_comp(xv), lower=m.ObjBound, time=time.time() - t0,
                certified=m.Status == GRB.OPTIMAL)


# ------------------------------------------------------------------ SA, hard budget
def sa_hard(P: Problem, seed=0, sweeps=15000, T0=0.1, T1=1e-4):
    """Feasible-only SA. Moves: flip one cell (add/drop) or swap one in / one out."""
    rng = np.random.default_rng(seed)
    S2 = 2 * P.S
    d = np.diag(P.S).copy()
    x = np.zeros(P.n)
    spent = 0.0
    field = np.zeros(P.n)                       # (2 S x)_i
    E = P.E(x)
    best, bestE = x.copy(), E
    steps = sweeps * P.n
    Ts = T0 * (T1 / T0) ** (np.arange(steps) / steps)
    for T in Ts:
        if rng.random() < 0.7:                  # single flip
            i = rng.integers(P.n)
            s = 1 - 2 * x[i]
            dc = s * P.cost[i]
            if spent + dc > P.B + 1e-6:
                continue
            dE = s * field[i] + d[i]
            if dE <= 0 or rng.random() < np.exp(-dE / T):
                x[i] += s; spent += dc; E += dE; field += s * S2[i]
        else:                                   # swap: one in, one out
            on, off = np.flatnonzero(x), np.flatnonzero(x == 0)
            if not len(on) or not len(off):
                continue
            i, j = rng.choice(off), rng.choice(on)
            dc = P.cost[i] - P.cost[j]
            if spent + dc > P.B + 1e-6:
                continue
            dE = field[i] + d[i] - field[j] + d[j] - S2[i, j]
            if dE <= 0 or rng.random() < np.exp(-dE / T):
                x[i], x[j] = 1, 0; spent += dc; E += dE; field += S2[i] - S2[j]
        if E < bestE - 1e-12:
            best, bestE = x.copy(), E
    return dict(x=best.astype(bool), E=P.E(best))


# ------------------------------------------------------------------ SA on penalised QUBO
def sa_qubo(P: Problem, seed=0, num_reads=100, sweeps=5000, l1=None, l2=None):
    """dwave-samplers SA on the penalised QUBO (what you would send to D-Wave)."""
    from dwave.samplers import SimulatedAnnealingSampler
    sc = P.cost.mean()
    scale = np.abs(P.S).max()
    l1 = 0.2 * scale if l1 is None else l1      # tuned on `large` (grid in the README)
    l2 = 0.05 * scale if l2 is None else l2
    c, b = P.cost / sc, P.B / sc
    Q = P.S + l2 * np.outer(c, c)
    lin = (l1 - 2 * l2 * b) * c
    qubo = {}
    for i in range(P.n):
        qubo[(i, i)] = Q[i, i] + lin[i]
        for j in range(i + 1, P.n):
            if Q[i, j] != 0:
                qubo[(i, j)] = 2 * Q[i, j]
    ss = SimulatedAnnealingSampler().sample_qubo(qubo, num_reads=num_reads, num_sweeps=sweeps,
                                                 seed=seed)
    best, bestE, nfeas = None, np.inf, 0
    for rec in ss.record.sample:
        x = rec.astype(float)
        if not P.feasible(x):
            x = repair(P, x)
        else:
            nfeas += 1
        e = P.E(x)
        if e < bestE:
            best, bestE = x, e
    return dict(x=best.astype(bool), E=bestE, feasible_frac=nfeas / num_reads)


def repair(P: Problem, x):
    """Drop the cell whose removal hurts least per unit cost until the budget holds."""
    x = x.copy()
    while not P.feasible(x):
        on = np.flatnonzero(x)
        f = 2 * P.S[on] @ x
        dE = -(f - np.diag(P.S)[on])            # energy change when removing
        x[on[np.argmin(dE / P.cost[on])]] = 0
    return x


# ------------------------------------------------------------------ greedy
def greedy(P: Problem):
    x = np.zeros(P.n)
    while True:
        off = np.flatnonzero(x == 0)
        off = off[P.cost[off] + P.cost @ x <= P.B + 1e-6]
        if not len(off):
            break
        dE = 2 * P.S[off] @ x + np.diag(P.S)[off]
        k = np.argmin(dE / P.cost[off])
        if dE[k] >= 0:
            break
        x[off[k]] = 1
    return dict(x=x.astype(bool), E=P.E(x))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance", type=Path)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("results/classical_large.json"))
    args = ap.parse_args()
    P = Problem(args.instance)
    print(f"n = {P.n}, edges = {len(P.edges)}, habitats = {len(P.A)}, B = {P.B:,.1f}")
    out = {}

    print("\n[MILP / Gurobi, cutting planes]")
    r = solve_milp_gurobi(P)
    out["milp_gurobi"] = {k: r[k] for k in ("E", "lower", "time", "certified", "rounds")}
    opt = r["E"]
    print(f"  E = {r['E']:+.6f}  certified={r['certified']}  {r['time']:.1f}s")

    print("\n[MILP / HiGHS (open source), cutting planes]")
    r = solve_milp(P)
    out["milp_highs"] = {k: r[k] for k in ("E", "lower", "time", "certified", "rounds")}
    print(f"  E = {r['E']:+.6f}  certified={r['certified']}  {r['time']:.1f}s")

    print("\n[MIQP / Gurobi, QUBO written as is, 120 s limit]")
    r = solve_miqp(P, time_limit=120, compact=False)
    out["miqp_gurobi"] = dict(E=r["E"], lower=r["lower"], time=r["time"], certified=r["certified"])
    print(f"  E = {r['E']:+.6f}  bound {r['lower']:+.6f}  certified={r['certified']}  {r['time']:.1f}s")

    def runs(name, fn):
        Es, ts, extra = [], [], []
        for s in range(args.seeds):
            t = time.time(); r = fn(s); ts.append(time.time() - t); Es.append(r["E"])
            extra.append(r.get("feasible_frac"))
        Es = np.array(Es)
        hit = int(np.sum(np.abs(Es - opt) < 1e-6))
        out[name] = dict(best=float(Es.min()), mean=float(Es.mean()), std=float(Es.std()),
                         time_mean=float(np.mean(ts)), hits=hit, seeds=args.seeds,
                         feasible_frac=None if extra[0] is None else float(np.mean(extra)))
        print(f"  best {Es.min():+.6f}  mean {Es.mean():+.6f} ± {Es.std():.4f}  "
              f"hit optimum {hit}/{args.seeds}  {np.mean(ts):.1f}s/run"
              + ("" if extra[0] is None else f"  feasible samples {np.mean(extra):.0%}"))

    print("\n[SA, hard budget]")
    runs("sa_hard", lambda s: sa_hard(P, seed=s))
    print("\n[SA on penalised QUBO (dwave-samplers)]")
    runs("sa_qubo", lambda s: sa_qubo(P, seed=s))
    print("\n[Greedy]")
    g = greedy(P)
    out["greedy"] = dict(E=g["E"])
    print(f"  E = {g['E']:+.6f}")

    out["optimum"] = opt
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\noptimum = {opt:+.6f}  -> {args.out}")


if __name__ == "__main__":
    main()
