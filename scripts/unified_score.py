"""One scorer for every plan in the project (final comparison, 2 Dec 2026).

H is the formula of src/config.py, built by src/prepare_data.build_objective with the weights and
clip of each tier. This script:
  1. finds the exact optimum of small and medium by enumeration (budget as a hard rule);
  2. finds the price MU of the config rule (smallest grid value whose priced minimum fits the
     budget; grid in H/2 units, so MU_H = 2 x grid value) and the plan that is the priced minimum;
  3. re-scores every plan the team reported (teammates' solucao_*.json: CP-SAT, SA, QPU; the
     certified MILP plan of the large map; results/selected_plans.csv) and checks the H they state.
Output: results/final/rescore.csv and results/final/instances.json. Exits non-zero on a mismatch.

usage: python -I scripts/unified_score.py [<folder with solucao_*.json>]
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402
from prepare_data import build_graph, build_objective, load_cells  # noqa: E402

OUT = ROOT / "results/final"
TEAM_FILES = {"small": "solucao_facil", "medium": "solucao_medio", "large": "solucao_dificil"}
TOL = 1e-4


class Tier:
    """H(x) = x^T Q x + offset for one instance, Q upper-triangular (prepare_data convention)."""

    def __init__(self, tier: str):
        self.tier = tier
        folder = ROOT / "data/amazon" / tier
        self.df = load_cells(folder / "cells.csv")
        self.meta = json.loads((folder / "meta.json").read_text())
        self.g = build_graph(self.df)
        beta, gamma = C.weights(tier)
        self.Q, self.offset, _ = build_objective(
            self.df, self.g, self.meta, beta, gamma, clip=C.HAMILTONIAN[tier]["clip_area"])
        self.S = (self.Q + self.Q.T) / 2
        self.free = list(self.g["free_cells"])
        self.idx = self.g["qubit_index"]
        self.n = len(self.free)
        self.cost = self.df.loc[self.free, "cost"].to_numpy(float)
        self.B = float(self.meta["budget"])

    def x_of(self, cells) -> np.ndarray:
        x = np.zeros(self.n)
        for c in cells:
            x[self.idx[int(c)]] = 1.0
        return x

    def cells_of(self, x) -> list[int]:
        return [int(self.free[i]) for i in np.flatnonzero(np.asarray(x) > 0.5)]

    def H(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        return np.einsum("ki,ij,kj->k", X, self.S, X, optimize=True) + self.offset

    def all_x(self) -> np.ndarray:
        """Every plan, var 0 = MSB (toolkit convention)."""
        ks = np.arange(2**self.n, dtype=np.int64)
        return ((ks[:, None] >> (self.n - 1 - np.arange(self.n))) & 1).astype(np.int8)

    def enumerate(self) -> dict:
        X = self.all_x()
        H = np.empty(len(X))
        for s in range(0, len(X), 1 << 16):
            H[s:s + (1 << 16)] = self.H(X[s:s + (1 << 16)])
        spend = X @ (self.cost / self.B)
        feas = spend <= 1 + 1e-9
        kstar = int(np.flatnonzero(feas)[np.argmin(H[feas])])
        mu = None
        for m_half in C.geomspace(C.MU_GRID_SMALL_MEDIUM):
            k = int(np.argmin(H + 2 * m_half * spend))
            if feas[k]:
                mu, kmu = 2 * float(m_half), k
                break
        return dict(X=X, H=H, feas=feas, kstar=kstar, mu=mu, kmu=kmu)


def plan_row(t: Tier, source: str, method: str, cells, stated_H=None) -> dict:
    x = t.x_of(cells)
    H = float(t.H(x)[0])
    spend = float(x @ t.cost)
    ok = stated_H is None or abs(H - float(stated_H)) < TOL
    return dict(tier=t.tier, source=source, method=method, n_cells=len(cells),
                cells=";".join(str(c) for c in sorted(cells)), H=round(H, 6),
                stated_H=None if stated_H is None else float(stated_H),
                budget_used=round(spend / t.B, 4), feasible=spend <= t.B + 1e-6,
                matches=ok)


def main():
    team_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads"
    OUT.mkdir(parents=True, exist_ok=True)
    rows, info = [], {}
    for tier in ("small", "medium", "large"):
        t = Tier(tier)
        info[tier] = dict(n=t.n, budget=t.B, beta=C.weights(tier)[0], gamma=C.weights(tier)[1],
                          clip=C.HAMILTONIAN[tier]["clip_area"], offset=t.offset,
                          n_edges=len(t.g["free_edges"]))
        if t.n <= 20:
            e = t.enumerate()
            opt_cells = t.cells_of(e["X"][e["kstar"]])
            mu_cells = t.cells_of(e["X"][e["kmu"]])
            info[tier].update(opt_H=float(e["H"][e["kstar"]]), opt_cells=opt_cells,
                              n_feasible=int(e["feas"].sum()), mu_H_units=e["mu"],
                              priced_min_cells=mu_cells,
                              priced_min_H=float(e["H"][e["kmu"]]),
                              duality_gap=bool(e["kmu"] != e["kstar"]))
            rows.append(plan_row(t, "enumeration", "exact optimum", opt_cells))
            rows.append(plan_row(t, "enumeration", f"priced-QUBO minimum (mu={e['mu']:.4g})",
                                 mu_cells))
        else:
            cl = json.loads((ROOT / "results/classical_large.json").read_text())
            rows.append(plan_row(t, "classical_large.json", "certified MILP optimum",
                                 cl["optimum_cells"], cl["optimum"]))
            info[tier].update(opt_H=float(cl["optimum"]), opt_cells=cl["optimum_cells"])
        # teammates' files
        p = team_dir / f"{TEAM_FILES[tier]}.json"
        if p.exists():
            d = json.loads(p.read_text())
            for key in ("cpsat", "simulated_annealing"):
                if key in d and d[key].get("solution"):
                    s = d[key]["solution"]
                    rows.append(plan_row(t, p.name, key, s["selected_cells"], s["objective_pure"]))
        pq = team_dir / f"{TEAM_FILES[tier]}_qpu.json"
        if pq.exists():
            d = json.loads(pq.read_text())
            rows.append(plan_row(t, pq.name, "D-Wave QPU", d["selected_cells"],
                                 d["objective_pure"]))
        # earlier project plans
        with open(ROOT / "results/selected_plans.csv") as f:
            rows.extend(plan_row(t, "selected_plans.csv", r["method"],
                                 [int(c) for c in r["cell_ids"].split(";")], r["H"])
                        for r in csv.DictReader(f) if r["size"] == tier)
    with open(OUT / "rescore.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "instances.json").write_text(json.dumps(info, indent=2))
    for r in rows:
        flag = "" if r["matches"] else "   <-- MISMATCH"
        print(f"{r['tier']:6s} {r['method'][:40]:40s} H={r['H']:+.5f} "
              f"stated={r['stated_H']} budget={r['budget_used']:.3f}{flag}")
    for tier, d in info.items():
        print(tier, {k: v for k, v in d.items() if k not in ("offset",)})
    bad = [r for r in rows if not r["matches"]]
    if bad:
        sys.exit(f"{len(bad)} mismatches")


if __name__ == "__main__":
    main()
