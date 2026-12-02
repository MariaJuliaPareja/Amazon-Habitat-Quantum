"""Final comparison tables: SA, QA, QAOA and BF-DCQO on small, medium and the large map.

Only the four methods of the final comparison (src/config.py section 3b). Sources (all measured):
  SA       results/final/sa_pershot.csv, results/final/sa_whole_map.csv (scripts/sa_dwave.py;
           whole map with three budget encodings: price at the config MU, the BF-DCQO chunk
           penalty, and the penalty tuned on the whole map)
  QA       D-Wave QPU: the teammates' solucao_*_qpu.json (summaries, re-scored by
           scripts/unified_score.py); digitized annealing K = 50: results/cmp_*, large_cmp_*
  QAOA     "CVaR-QAOA p=3" rows of results/cmp_* and large_cmp_* (scripts/quantum_compare.py,
           scripts/large_compare.py)
  BF-DCQO  "BF-DCQO (10 iterations)" rows of the same files; Fog of War on the whole map:
           results/final/large_map_bfdcqo.csv (scripts/fow_bfdcqo.py), results/olp_large.csv
Aggregation: small = mean over seeds 0-2, medium = seed 0 (SA: mean of 3 seeds), large chunks =
median over the 7 chunks that change the plan. samples_to_99 = ln(0.01) / ln(1 - p_opt), the
number of samples for a 99 % chance of drawing the optimum at least once.
Outputs: results/final/summary.csv, results/final/large_map.csv, results/final/qa_qpu.csv

usage: python -I scripts/final_tables.py [<folder with solucao_*_qpu.json>]
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402

R, OUT = ROOT / "results", ROOT / "results/final"
LABELS = {  # family -> (variant, solver label in the per-shot CSVs)
    "QA": ("digitized annealing, Ket sim", "digitized annealing K=50"),
    "QAOA": ("CVaR-QAOA p=3, Ket sim", "CVaR-QAOA p=3"),
    "BF-DCQO": ("toolkit, 10 x 1000 shots, Ket sim", "BF-DCQO (10 iterations)"),
}
INSTANCES = ("small", "medium", "large chunks")


def to99(p):
    if p <= 0:
        return math.inf
    if p >= 1:
        return 1
    return math.ceil(math.log(0.01) / math.log1p(-p))


def pershot_frames():
    small = pd.concat([pd.read_csv(R / f"cmp_small_{s}.csv") for s in C.SEEDS])
    small["instance"] = "small"
    medium = pd.read_csv(R / "cmp_medium_0.csv")
    medium["instance"] = "medium"
    large = pd.concat([pd.read_csv(R / f"large_cmp_{r}_0_all.csv")
                       for r in C.LARGE_CHUNK_ROWS])
    large["instance"] = "large chunks"
    return {"small": small, "medium": medium, "large chunks": large}


def summary(team_dir: Path, info: dict):
    frames = pershot_frames()
    rows = []
    sa = pd.read_csv(OUT / "sa_pershot.csv")
    for inst in INSTANCES:
        d = sa[sa.tier == inst]
        if inst == "large chunks":
            d = d.groupby("chunk_row")[["p_opt", "p_near", "p_feas", "gap_to_opt"]].mean()
            agg = d.median()
        else:
            agg = d[["p_opt", "p_near", "p_feas", "gap_to_opt"]].mean()
        rows.append(dict(family="SA", variant="dwave-samplers, 1000 reads, CPU", instance=inst,
                         p_opt=agg.p_opt, p_near=agg.p_near, p_feas=agg.p_feas,
                         best_H_gap=agg.gap_to_opt, circuit_evals=0, two_qubit_gates=0,
                         seconds=float(sa[sa.tier == inst].seconds.mean())))
    for fam, (variant, label) in LABELS.items():
        for inst in INSTANCES:
            d = frames[inst]
            d = d[d.solver == label]
            how = "median" if inst == "large chunks" else "mean"
            if inst == "large chunks":
                d = d.groupby("chunk_row")[["p_opt", "p_near", "p_feas", "circuit_evals",
                                            "cnot_per_circuit", "seconds"]].mean()
            agg = getattr(d[["p_opt", "p_near", "p_feas", "circuit_evals", "cnot_per_circuit",
                             "seconds"]], how)()
            rows.append(dict(family=fam, variant=variant, instance=inst, p_opt=agg.p_opt,
                             p_near=agg.p_near, p_feas=agg.p_feas,
                             best_H_gap=0.0 if agg.p_opt > 0 else None,
                             circuit_evals=agg.circuit_evals,
                             two_qubit_gates=agg.cnot_per_circuit, seconds=agg.seconds))
    # D-Wave QPU (teammates): one run of 1000 reads per instance, summaries only
    qpu = []
    for inst, name in (("small", "solucao_facil_qpu"), ("medium", "solucao_medio_qpu")):
        p = team_dir / f"{name}.json"
        if not p.exists():
            continue
        q = json.loads(p.read_text())
        gap = q["objective_pure"] - info[inst]["opt_H"]
        qpu.append(dict(instance=inst, reads=q["num_reads"],
                        annealing_time_us=q["annealing_time_us"],
                        wall_seconds=q["wall_seconds"], p_feas=q["feasible_fraction"],
                        p_opt=q["p_opt_sampled"], best_feasible_H=q["objective_pure"],
                        gap_to_opt=gap, cells=";".join(map(str, q["selected_cells"]))))
        rows.append(dict(family="QA", variant="D-Wave QPU, 1000 reads, 50 us", instance=inst,
                         p_opt=q["p_opt_sampled"], p_near=None, p_feas=q["feasible_fraction"],
                         best_H_gap=gap, circuit_evals=1, two_qubit_gates=None,
                         seconds=q["wall_seconds"]))
    if qpu:
        pd.DataFrame(qpu).to_csv(OUT / "qa_qpu.csv", index=False)
    df = pd.DataFrame(rows)
    df["samples_to_99"] = df.p_opt.map(to99)
    order = {"SA": 0, "QA": 1, "QAOA": 2, "BF-DCQO": 3}
    df = df.sort_values(["instance", "family", "variant"],
                        key=lambda s: s.map(order) if s.name == "family" else s)
    df.to_csv(OUT / "summary.csv", index=False)
    return df


def large_map(info):
    H_star = info["large"]["opt_H"]
    rows = [dict(family="optimum", variant="certified MILP (HiGHS and Gurobi)", run=0,
                 H=H_star, gap_pct=0.0, budget_used=None, seconds=None, note="reference")]
    sa = pd.read_csv(OUT / "sa_whole_map.csv")
    rows += [dict(family="SA", variant=f"whole map, 200 variables ({r.mu_rule}"
                  + ("" if pd.isna(r.mu) else f", mu={r.mu}") + ")",
                  run=r.seed, H=r.H, gap_pct=r.gap_pct, budget_used=r.budget_used,
                  seconds=r.seconds, note=f"p_feas {r.p_feas:.3f}") for r in sa.itertuples()]
    p = OUT / "large_map_bfdcqo.csv"
    if p.exists():
        bf = pd.read_csv(p)
        rows += [dict(family="BF-DCQO", variant=f"Fog of War, 20-cell chunks [{r.backend}]",
                      run=r.seed, H=r.H, gap_pct=r.gap_pct, budget_used=r.budget_used,
                      seconds=r.seconds, note=f"{r.chunks} chunks") for r in bf.itertuples()]
    olp = pd.read_csv(R / "olp_large.csv")
    if p.exists():  # the Qiskit runs were repeated above with the same seeds (identical H)
        olp = olp[~olp.solver.str.contains("qiskit")]
    rows += [dict(family="BF-DCQO", variant=f"Fog of War, earlier runs [{r.solver.split('[')[1]}",
                  run=r.run, H=r.H, gap_pct=round(100 * (r.H - H_star) / abs(H_star), 3),
                  budget_used=r.budget_used, seconds=r.seconds, note=f"{r.chunks} chunks")
             for r in olp.itertuples()]
    emb = pd.read_csv(OUT / "qa_embedding.csv")
    for r in emb[emb.instance == "large (whole map)"].itertuples():
        rows.append(dict(family="QA", variant=f"whole map on {r.hardware} (embedding only)",
                         run=None, H=None, gap_pct=None, budget_used=None, seconds=None,
                         note=(f"embeds: {r.physical_qubits:.0f} physical qubits, chains up to "
                               f"{r.max_chain:.0f}" if r.embeds else
                               f"does not embed (largest clique {r.largest_clique})")))
    rows.append(dict(family="QAOA", variant="whole map", run=None, H=None, gap_pct=None,
                     budget_used=None, seconds=None,
                     note="not run: 200 qubits; a statevector needs 16 x 2^200 bytes"))
    pd.DataFrame(rows).to_csv(OUT / "large_map.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    return pd.DataFrame(rows)


def main():
    team_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads"
    info = json.loads((OUT / "instances.json").read_text())
    s = summary(team_dir, info)
    lm = large_map(info)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(s.drop(columns=["variant"]).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
        print(lm[["family", "variant", "run", "H", "gap_pct", "note"]].to_string(index=False))
    assert np.isfinite(info["large"]["opt_H"])


if __name__ == "__main__":
    main()
