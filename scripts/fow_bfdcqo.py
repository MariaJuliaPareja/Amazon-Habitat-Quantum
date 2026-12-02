"""Large map (200 cells): Fog of War with the toolkit BF-DCQO as chunk solver, with viewer export.

Fog of War is used for BF-DCQO only (SA runs on the whole map; QA and QAOA are measured on the
20-cell subproblems, see STATE.md "Final comparison"). Same loop, chunk QUBO (unbalanced budget
penalty of src/bf_dcqo.py) and solver settings as scripts/olp_large.py (BF_TOOLKIT_FOW), plus:
  - a viewer export results/fow_bfdcqo_toolkit_<seed>.json (format of src/fog_of_war_demo.py);
  - one row per run in results/final/large_map.csv (H, gap to the certified optimum, cells).
Each chunk keeps its best sample within budget by the true objective, or its current plan.

usage: python -I scripts/fow_bfdcqo.py <seed> [qiskit|ket|qlm]
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from large_benchmark import describe  # noqa: E402
from olp_backends import BACKENDS  # noqa: E402
from olp_large import chunk_qubo  # noqa: E402
from qhack import bfdcqo as _bf  # noqa: E402
from qhack.qubo.model import bits_from_int  # noqa: E402

import config as C  # noqa: E402
import fog_of_war_demo as F  # noqa: E402
from bf_dcqo import chunk_problem  # noqa: E402
from prepare_data import load_cells  # noqa: E402

TK, FOW = C.BF_TOOLKIT, C.BF_TOOLKIT_FOW


def make_solver(fw, seed, backend, log):
    state = BACKENDS[backend]
    calls = iter(range(10**6))

    def solve(chunk):
        S, lin, cost, B, x0 = chunk_problem(fw, chunk)
        S = (S + S.T) / 2
        q = chunk_qubo(S, lin, cost, B)
        k = q.n

        def sample(hb, rng):
            p = np.abs(state(q, hb)) ** 2
            ks, cs = np.unique(rng.choice(2**k, size=FOW["shots"], p=p / p.sum()),
                               return_counts=True)
            return {int(a): int(c) for a, c in zip(ks, cs, strict=True)}

        t = time.perf_counter()
        r = _bf.bf_loop(q, sample, FOW["n_iter"], TK["cvar_alpha"], TK["kappa"],
                        TK["signed_final"], seed * 1000 + next(calls), None)
        best_x = np.asarray(x0, bool)
        best_E = float(best_x @ S @ best_x + lin @ best_x) if cost @ best_x <= B + 1e-6 else np.inf
        n_feas = n_all = 0
        for c in r.all_counts:
            for key, v in c.items():
                x = np.asarray(bits_from_int(int(key), k), bool)
                n_all += v
                if cost @ x <= B + 1e-6:
                    n_feas += v
                    e = float(x @ S @ x + lin @ x)
                    if e < best_E - 1e-12:
                        best_E, best_x = e, x
        log.append(dict(k=k, seconds=time.perf_counter() - t, p_feas=n_feas / max(1, n_all)))
        new = fw.x.copy()
        new[np.array(chunk)] = best_x
        return new

    return solve


def main():
    seed = int(sys.argv[1])
    backend = sys.argv[2] if len(sys.argv) > 2 else "qiskit"
    df = load_cells(ROOT / "data/amazon/large/cells.csv")
    meta = json.loads((ROOT / "data/amazon/large/meta.json").read_text())
    fw = F.FogOfWar(df, meta)
    log = []
    fw.solve_chunk = make_solver(fw, seed, backend, log)
    rec = F.RunRecorder(fw, "bfdcqo_toolkit")
    energies = [fw.energy()]

    def on_load(it, s, chunk, tabu, phase):
        rec.on_load(it, s, chunk, tabu, phase)
        rec.mark_solve_start()

    def on_solved(it, chunk, changed, tabu, phase):
        rec.on_solved(it, chunk, changed, tabu, phase)
        print(f"[seed {seed}] chunk {it} {phase}: H = {fw.energy():.5f} "
              f"({log[-1]['seconds']:.1f} s, k = {log[-1]['k']})", flush=True)

    t = time.perf_counter()
    F.explore(fw, energies, on_load, on_solved)
    secs = time.perf_counter() - t
    ref = F.load_reference(fw.free)
    payload = F.build_payload(fw, rec, "bfdcqo_toolkit", seed, "large", ref)
    payload["method_label"] = "BF-DCQO (toolkit) in Fog of War"
    payload["backend"] = backend
    (ROOT / f"results/fow_bfdcqo_toolkit_{seed}.json").write_text(json.dumps(payload, indent=1))
    d = describe(fw, fw.x.copy())
    row = dict(method="BF-DCQO (Fog of War)", backend=backend, seed=seed,
               chunks=len(energies) - 1, seconds=round(secs, 1),
               gap_pct=round(100 * (d["H"] - ref["H_star"]) / abs(ref["H_star"]), 3),
               mean_chunk_p_feas=round(float(np.mean([r["p_feas"] for r in log])), 4),
               **d, cell_ids=";".join(str(int(fw.free[i])) for i in np.flatnonzero(fw.x)))
    out = ROOT / "results/final/large_map_bfdcqo.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(row, flush=True)


if __name__ == "__main__":
    main()
