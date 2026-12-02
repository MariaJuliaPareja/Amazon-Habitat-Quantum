#!/usr/bin/env python3
"""Unify Challenge 4 results into results/unified/.

Inputs are read-only. Every number is taken from a file or recomputed from
data/amazon/<tier>/cells.csv plus the budget and targets that file needs.
Small and medium budget and targets are written only under
results/unified/private/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prepare_data import build_graph, build_objective, load_cells  # noqa: E402

OUT = ROOT / "results" / "unified"
PRIVATE = OUT / "private"
INP = OUT / "inputs"  # teammates' solution files and the state note
HABS = ["forest", "flooded_forest", "wetland", "grassland"]

# Documented in results/LARGE_COMPARE.md, not chosen here.
CHUNK_GROUPS = {
    "plan-changing chunks [0,1,2,3,4,5,7]": {"0", "1", "2", "3", "4", "5", "7"},
    "converged chunk [8]": {"8"},
    "17-cell smoke chunk [6]": {"6"},
}

# p_opt that is an exact distribution, not a hit count. Rule-of-three does not apply.
EXACT_PROBABILITY = {
    "uniform random",
    "BF-DCQO (10 iterations)",
    "BF-DCQO last iteration",
    "DCQO, no bias (1 shot type)",
    "DCQO, no bias",
    "digitized annealing K=50",
    "BF-DCQO toolkit [ket]",
    "BF-DCQO toolkit [qiskit]",
    "BF-DCQO toolkit [qlm]",
    "BF-DCQO [ket]",
    "BF-DCQO [qiskit]",
    "BF-DCQO [qlm]",
}

COLUMNS = [
    "tier", "method", "family", "budget_encoding", "backend", "n_runs",
    "H", "gap_abs", "gap_rel", "budget_used", "n_cells", "cells", "feasible",
    "p_opt", "p_near", "p_feas", "p_opt_ub", "two_qubit_gates", "seconds",
    "deficit_closed_frac", "pct_of_target", "source_file", "caveat",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fnum(x):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return ""
    if isinstance(x, (bool, np.bool_)):
        return "true" if bool(x) else "false"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return repr(float(x))


def jcompact(obj):
    if obj is None:
        return ""
    return json.dumps(obj, separators=(",", ":"), sort_keys=True)


def mean(xs):
    xs = [float(x) for x in xs if x is not None and x != ""]
    if not xs:
        return None
    return float(np.mean(xs))


def unique_or_none(xs):
    vals = []
    for x in xs:
        if x is None or x == "":
            continue
        vals.append(x)
    if not vals:
        return None, "missing"
    uniq = []
    for v in vals:
        if not any(v == u or (isinstance(v, float) and isinstance(u, float) and math.isclose(v, u, rel_tol=0, abs_tol=0)) for u in uniq):
            # float identity via repr so 0.0 and 0 stay one value
            if all(repr(v) != repr(u) for u in uniq):
                uniq.append(v)
    if len(uniq) == 1:
        return uniq[0], None
    return None, uniq


class Problem:
    def __init__(self, tier, beta, gamma, clip, meta, meta_source):
        self.tier = tier
        self.beta = beta
        self.gamma = gamma
        self.clip = clip
        self.meta = meta
        self.meta_source = meta_source
        self.B = float(meta["budget"])
        folder = ROOT / "data" / "amazon" / tier
        self.df = load_cells(folder / "cells.csv")
        self.graph = build_graph(self.df)
        self.free = self.graph["free_cells"]
        self.idx = self.graph["qubit_index"]
        self.Q, self.offset, self.D = build_objective(
            self.df, self.graph, meta, beta=beta, gamma=gamma, clip=clip)
        self.cost = self.df.loc[self.free, "cost"].to_numpy(float)
        self.n = len(self.free)
        self.ha = {h: self.df.loc[self.free, f"{h}_ha"].to_numpy(float) for h in HABS}

    def mask(self, cell_ids):
        x = np.zeros(self.n, dtype=float)
        unknown = [c for c in cell_ids if c not in self.idx]
        if unknown:
            raise KeyError(f"{self.tier}: cell ids not free: {unknown}")
        for c in cell_ids:
            x[self.idx[c]] = 1.0
        return x

    def energy(self, x):
        x = np.asarray(x, float)
        return float(x @ self.Q @ x + self.offset)

    def energy_many(self, X):
        return (X @ self.Q * X).sum(axis=1) + self.offset

    def spent(self, x):
        return float(self.cost @ np.asarray(x, float))

    def feasible(self, x):
        return self.spent(x) <= self.B + 1e-6

    def cells_of(self, x):
        x = np.asarray(x)
        return [self.free[i] for i in range(self.n) if x[i] > 0.5]

    def coverage(self, cell_ids):
        x = self.mask(cell_ids)
        deficit, pct = {}, {}
        for h in HABS:
            t = self.meta["targets"][h]
            target = float(t["target_ha"])
            already = float(t.get("already_protected_ha", 0.0))
            D = target - already
            raw = float(self.ha[h] @ x)
            if D > 0:
                contrib = np.minimum(self.ha[h], D) if True else self.ha[h]
                # Per-cell clip is the classical_large.json definition of
                # "deficit closed". The solucao files then clip the ratio at 1.
                closed = float(contrib @ x) / D
            else:
                closed = None
            deficit[h] = None if closed is None else min(1.0, closed)
            deficit[h + "_unclipped"] = closed
            pct[h] = (already + raw) / target
        return deficit, pct

    def enumerate(self, mu):
        n = self.n
        bits = np.arange(1 << n, dtype=np.uint32)
        shifts = np.arange(n, dtype=np.uint32)
        X = ((bits[:, None] >> shifts) & 1).astype(np.float64)
        E = self.energy_many(X)
        spend = X @ self.cost
        feas = spend <= self.B + 1e-6
        pen = E + mu * spend / self.B
        feas_idx = np.flatnonzero(feas)
        star = int(feas_idx[np.argmin(E[feas_idx])])
        pmin = int(np.argmin(pen))
        rank = int(1 + np.count_nonzero(pen < pen[star] - 1e-12))
        return {
            "n_plans": int(1 << n),
            "n_feasible": int(feas.sum()),
            "H_star": float(E[star]),
            "cells": self.cells_of(X[star]),
            "budget_used": float(spend[star] / self.B),
            "penalty_min_H": float(E[pmin]),
            "penalty_min_penalty": float(pen[pmin]),
            "penalty_min_cells": self.cells_of(X[pmin]),
            "penalty_min_feasible": bool(feas[pmin]),
            "penalty_min_budget_used": float(spend[pmin] / self.B),
            "penalty_at_star": float(pen[star]),
            "rank_of_true_optimum": rank,
            "mu": float(mu),
        }


def row(**kw):
    base = {c: None for c in COLUMNS}
    base.update(kw)
    return base


def family_of(method, kind):
    return kind


def shots_for(method):
    """Return N when p_opt is a hit rate, else None (exact probability)."""
    if method in EXACT_PROBABILITY or method.startswith("uniform random"):
        return None
    if method.startswith("SA restarts"):
        return 10_000
    if method.startswith("XY-QAOA") or method.startswith("QAOA") or method.startswith("CVaR") \
            or method.startswith("warm-start") or method.startswith("FALQON"):
        return 200_000
    if method == "RQAOA (single answer)":
        return 1
    if method.startswith("BF-DCQO project") or method.startswith("null model"):
        return 6 * 4000
    return None


def apply_gap(rec, H, Hstar):
    if H is None or Hstar is None:
        return
    rec["H"] = float(H)
    rec["gap_abs"] = float(H - Hstar)
    rec["gap_rel"] = float((H - Hstar) / abs(Hstar))


def attach_plan(rec, prob, cell_ids, reported_H, conflicts, label):
    cov_def, pct = prob.coverage(cell_ids)
    H = prob.energy(prob.mask(cell_ids))
    apply_gap(rec, H, None)  # gap filled by caller after H* is known
    rec["H"] = H
    rec["_recomputed"] = True
    rec["n_cells"] = len(cell_ids)
    rec["cells"] = ";".join(str(c) for c in cell_ids)
    rec["budget_used"] = prob.spent(prob.mask(cell_ids)) / prob.B
    rec["feasible"] = bool(rec["budget_used"] <= 1.0 + 1e-9)
    public_def = {h: cov_def[h] for h in HABS}
    rec["deficit_closed_frac"] = public_def
    rec["pct_of_target"] = {h: pct[h] for h in HABS}
    rec["_deficit_unclipped"] = {h: cov_def[h + "_unclipped"] for h in HABS}
    if reported_H is not None and abs(reported_H - H) > 1e-4:
        conflicts.append(
            f"{label}: |reported H {reported_H} - recomputed H {H}| = {abs(reported_H - H)} > 1e-4")
        rec["caveat"] = ((rec.get("caveat") or "") +
                         f" Reported H {reported_H} differs from recomputed H {H}.").strip()
    return H


def fill_gap(rec, Hstar):
    if rec.get("H") is not None and Hstar is not None:
        rec["gap_abs"] = float(rec["H"] - Hstar)
        rec["gap_rel"] = float((rec["H"] - Hstar) / abs(Hstar))


def p_opt_ub(p_opt, n):
    if p_opt is None or n is None:
        return None
    if float(p_opt) == 0.0 and n > 0:
        return 3.0 / n
    return None


def main():
    conflicts = []
    missing = []
    skipped = []

    expected_inputs = [
        INP / "solucao_facil.json",
        INP / "solucao_medio.json",
        INP / "solucao_dificil.json",
        INP / "solucao_facil_qpu.json",
        INP / "solucao_medio_qpu.json",
        ROOT / "results" / "classical_large.json",
        ROOT / "STATE.md",
        INP / "project_state.md",
        ROOT / "results" / "selected_cells.csv",
        ROOT / "results" / "large_benchmark.csv",
        ROOT / "results" / "OLP_SUMMARY.md",
        ROOT / "results" / "LARGE_COMPARE.md",
        ROOT / "notebooks" / "team_qaoa_cvar_with_section5.ipynb",
        ROOT / "notebooks" / "team_qaoa_cvar_no_slack.ipynb",
        ROOT / "data" / "amazon" / "small" / "cells.csv",
        ROOT / "data" / "amazon" / "medium" / "cells.csv",
        ROOT / "data" / "amazon" / "large" / "cells.csv",
        ROOT / "data" / "amazon" / "large" / "meta.json",
        ROOT / "data" / "amazon" / "small" / "meta.json",
        ROOT / "data" / "amazon" / "medium" / "meta.json",
    ]
    for pat in ("cmp_*.csv", "large_cmp_*.csv", "ket_sa_*.csv", "hubo_small.csv",
                "olp_solve.csv", "olp_large.csv", "olp_timing.csv", "xy_k6_medium_0.csv",
                "large_chunks.csv"):
        expected_inputs.extend(sorted((ROOT / "results").glob(pat)))

    present = []
    for p in expected_inputs:
        if not p.exists():
            missing.append(str(p.relative_to(ROOT)))
        else:
            present.append(p)

    by_hash = defaultdict(list)
    for p in present:
        by_hash[sha256(p)].append(p)
    used = []
    for digest, paths in by_hash.items():
        paths = sorted(paths, key=lambda q: (0 if "results/" in str(q.relative_to(ROOT)) else 1, str(q)))
        # Prefer the copy under results/ when both exist.
        keep = paths[0]
        for other in paths[1:]:
            skipped.append({
                "skipped": str(other.relative_to(ROOT)),
                "identical_to": str(keep.relative_to(ROOT)),
                "sha256": digest,
            })
        used.append(keep)

    def load_json(name):
        path = INP / name if (INP / name).is_file() else ROOT / name
        return json.loads(path.read_text(encoding="utf-8"))

    facil = load_json("solucao_facil.json")
    medio = load_json("solucao_medio.json")
    dificil = load_json("solucao_dificil.json")
    qpu_s = load_json("solucao_facil_qpu.json")
    qpu_m = load_json("solucao_medio_qpu.json")
    classical = load_json("results/classical_large.json")

    def meta_from_formulation(form):
        targets = {}
        for h, t in form["targets"].items():
            targets[h] = {
                "target_ha": t["target_ha"],
                "already_protected_ha": t["already_protected_ha"],
            }
        return {"budget": form["budget"], "targets": targets}

    def meta_from_disk(tier, form, sol_name):
        path = ROOT / "data" / "amazon" / tier / "meta.json"
        disk = json.loads(path.read_text(encoding="utf-8"))
        embedded = meta_from_formulation(form)
        ok = True
        if float(disk["budget"]) != float(embedded["budget"]):
            ok = False
            conflicts.append(
                f"{tier} budget in data/amazon/{tier}/meta.json differs from {sol_name}; "
                "the absolute values are only in results/unified/private/")
        for h in HABS:
            a, b = disk["targets"][h], embedded["targets"][h]
            if a["target_ha"] != b["target_ha"] or a["already_protected_ha"] != b["already_protected_ha"]:
                ok = False
                conflicts.append(
                    f"{tier} target {h} in meta.json differs from {sol_name}; "
                    "the hectare values are only in results/unified/private/")
        note = "matches" if ok else "DIFFERS FROM"
        return disk, f"data/amazon/{tier}/meta.json ({note} {sol_name} on budget and targets)"

    specs = {
        "small": dict(beta=0.10, gamma=0.10, clip=False,
                      mu=float(facil["formulation"]["mu"]), sol=facil, qpu=qpu_s),
        "medium": dict(beta=0.10, gamma=0.10, clip=False,
                       mu=float(medio["formulation"]["mu"]), sol=medio, qpu=qpu_m),
        "large": dict(beta=0.05, gamma=0.05, clip=True,
                      mu=float(dificil["formulation"]["mu"]), sol=dificil, qpu=None),
    }
    sol_names = {"small": "solucao_facil.json", "medium": "solucao_medio.json",
                 "large": "solucao_dificil.json"}
    for tier, sp in specs.items():
        disk, source = meta_from_disk(tier, sp["sol"]["formulation"], sol_names[tier])
        sp["meta"] = disk
        sp["meta_source"] = source

    problems = {}
    enums = {}
    for tier, sp in specs.items():
        if sp["beta"] != sp["sol"]["formulation"]["beta"] or sp["gamma"] != sp["sol"]["formulation"]["gamma"]:
            conflicts.append(f"{tier}: script parameters differ from the formulation block")
        if bool(sp["clip"]) != bool(sp["sol"]["formulation"]["clip_area"]):
            conflicts.append(f"{tier}: clip flag differs from the formulation block")
        problems[tier] = Problem(tier, sp["beta"], sp["gamma"], sp["clip"], sp["meta"], sp["meta_source"])

    for tier in ("small", "medium"):
        enums[tier] = problems[tier].enumerate(specs[tier]["mu"])

    # Large reference: MILP value and cells from classical_large.json, recomputed.
    large_cells = [int(c) for c in classical["optimum_cells"]]
    H_large = problems["large"].energy(problems["large"].mask(large_cells))
    cpsat_cells = [int(c) for c in dificil["cpsat"]["solution"]["selected_cells"]]
    if sorted(large_cells) != sorted(cpsat_cells):
        conflicts.append(
            f"large CP-SAT cells {sorted(cpsat_cells)} differ from MILP optimum_cells {sorted(large_cells)}")
    if abs(H_large - float(classical["optimum"])) > 1e-4:
        conflicts.append(
            f"large recomputed H {H_large} differs from classical_large.json optimum {classical['optimum']}")
    if abs(H_large - float(dificil["cpsat"]["solution"]["objective_pure"])) > 1e-4:
        conflicts.append(
            f"large recomputed H {H_large} differs from solucao_dificil CP-SAT objective")

    Hstar = {
        "small": enums["small"]["H_star"],
        "medium": enums["medium"]["H_star"],
        "large": H_large,
    }
    star_cells = {
        "small": enums["small"]["cells"],
        "medium": enums["medium"]["cells"],
        "large": sorted(large_cells),
    }

    # Expected anchors from the task. A mismatch is a conflict, not a rewrite.
    expect = {
        "small": (0.138198, {798, 799, 801, 804}, {799, 801, 811}, 83, 4096),
        "medium": (-0.602817, {21, 23, 798, 799, 800, 801}, None, 221, 1 << 20),
    }
    for tier, (h_exp, cells_exp, pen_exp, rank_exp, n_exp) in expect.items():
        en = enums[tier]
        if abs(en["H_star"] - h_exp) > 5e-7:
            conflicts.append(f"{tier} recomputed H* {en['H_star']} is not the expected {h_exp}")
        if set(en["cells"]) != cells_exp:
            conflicts.append(f"{tier} recomputed optimum cells {en['cells']} != {sorted(cells_exp)}")
        if en["n_plans"] != n_exp:
            conflicts.append(f"{tier} enumeration size {en['n_plans']} != {n_exp}")
        if en["rank_of_true_optimum"] != rank_exp:
            conflicts.append(
                f"{tier} penalty rank of the true optimum is {en['rank_of_true_optimum']} "
                f"of {en['n_plans']}, expected {rank_exp}")
        if pen_exp is not None and set(en["penalty_min_cells"]) != pen_exp:
            conflicts.append(
                f"{tier} penalty minimum cells {en['penalty_min_cells']} != {sorted(pen_exp)}")

    rows = []

    def add(rec):
        fill_gap(rec, Hstar[rec["tier"]])
        rows.append(rec)

    # --- reference optima and the two enumerated penalty minima
    for tier in ("small", "medium"):
        en = enums[tier]
        rec = row(tier=tier, method="enumeration (all 2^n plans)",
                  family="classical-exact", budget_encoding="native",
                  backend="numpy enumeration", n_runs=1, feasible=True,
                  source_file="data/amazon/{}/cells.csv + solucao formulation".format(tier),
                  caveat="H* recomputed on this tier's objective. Not comparable with other tiers.")
        attach_plan(rec, problems[tier], en["cells"], en["H_star"], conflicts, f"{tier} enumeration")
        add(rec)
        prec = row(tier=tier, method="penalty-QUBO global minimum (pipeline MU)",
                   family="classical-exact", budget_encoding="linear-price-MU",
                   backend="numpy enumeration", n_runs=1,
                   feasible=en["penalty_min_feasible"],
                   source_file="solucao_{}.json formulation.mu".format(
                       "facil" if tier == "small" else "medio"),
                   caveat=("Unconstrained minimum of E + MU * cost/B. "
                           f"Feasible under B: {en['penalty_min_feasible']}. "
                           f"Rank of the true constrained optimum under this penalty: "
                           f"{en['rank_of_true_optimum']} of {en['n_plans']}."))
        attach_plan(prec, problems[tier], en["penalty_min_cells"], None, conflicts,
                    f"{tier} penalty min")
        add(prec)

    rec = row(tier="large", method="MILP certified optimum",
              family="classical-exact", budget_encoding="native",
              backend="Gurobi and HiGHS (same plan)", n_runs=1, feasible=True,
              source_file="results/classical_large.json",
              caveat="H* recomputed from optimum_cells. beta=gamma=0.05, clip on. "
                     "CP-SAT on large returned this same cell set with status FEASIBLE, not proven.")
    attach_plan(rec, problems["large"], sorted(large_cells), float(classical["optimum"]),
                conflicts, "large MILP cells")
    add(rec)

    # --- pipeline v2 plans
    pipeline_src = {"small": "solucao_facil.json", "medium": "solucao_medio.json",
                    "large": "solucao_dificil.json"}
    for tier, sp in specs.items():
        sol = sp["sol"]
        src = pipeline_src[tier]
        cps = sol["cpsat"]
        proven = bool(cps["run"].get("optimality_proven"))
        crec = row(tier=tier, method="CP-SAT",
                   family="classical-exact" if proven or tier == "large" else "classical-heuristic",
                   budget_encoding="native",
                   backend=cps["run"]["backend"], n_runs=1,
                   seconds=float(cps["run"]["wall_seconds"]),
                   source_file=src,
                   caveat=("status " + cps["run"]["status"] +
                           (". Optimality proven." if proven else
                            ". Not proven. On large the cell set matches the MILP optimum; "
                            "the solver status is still FEASIBLE.")))
        if tier == "large" and not proven:
            crec["family"] = "classical-exact"
            crec["caveat"] += " Family is classical-exact because the plan matches the certified cells, not because CP-SAT proved it."
        cells = [int(c) for c in cps["solution"]["selected_cells"]]
        attach_plan(crec, problems[tier], cells, float(cps["solution"]["objective_pure"]),
                    conflicts, f"{tier} CP-SAT")
        reported_frac = float(cps["solution"]["budget_usage"])
        if abs(crec["budget_used"] - reported_frac) > 1e-3:
            conflicts.append(
                f"{tier} CP-SAT budget_used recomputed {crec['budget_used']} vs reported {reported_frac}")
        _check_coverage(crec, cps["solution"]["habitat_coverage"], conflicts, f"{tier} CP-SAT")
        add(crec)

        sa = sol["simulated_annealing"]
        srec = row(tier=tier, method="SA with linear price MU",
                   family="classical-heuristic", budget_encoding="linear-price-MU",
                   backend=sa["run"]["backend"], n_runs=int(sa["run"]["num_reads"]),
                   p_opt=float(sa["run"]["p_opt_sampled"]),
                   p_feas=float(sa["run"]["feasible_fraction"]),
                   seconds=float(sa["run"]["wall_seconds"]),
                   source_file=src,
                   caveat="linear-price encoding, not tuned. "
                          "This is one sample (best feasible by the pure objective), not the strength of SA. "
                          "n_runs is the number of reads.")
        if tier == "large":
            srec["caveat"] += " Spends well under B. Do not read this row as SA's best large result."
        scells = [int(c) for c in sa["solution"]["selected_cells"]]
        attach_plan(srec, problems[tier], scells, float(sa["solution"]["objective_pure"]),
                    conflicts, f"{tier} SA linear")
        srec["p_opt_ub"] = p_opt_ub(srec["p_opt"], int(sa["run"]["num_reads"]))
        _check_coverage(srec, sa["solution"]["habitat_coverage"], conflicts, f"{tier} SA linear")
        add(srec)

        qa = sol["quantum_annealing"]
        if tier == "large":
            add(row(tier="large", method="D-Wave QPU",
                    family="quantum-annealing", budget_encoding="linear-price-MU",
                    backend="not run", n_runs=None,
                    seconds=None, source_file=src,
                    caveat=qa.get("note") or qa.get("status")))
        else:
            qpu = sp["qpu"]
            qrec = row(tier=tier, method="D-Wave QPU",
                       family="quantum-annealing", budget_encoding="linear-price-MU",
                       backend=qpu["backend"], n_runs=int(qpu["num_reads"]),
                       p_opt=float(qpu["p_opt_sampled"]),
                       p_feas=float(qpu["feasible_fraction"]),
                       seconds=float(qpu["wall_seconds"]),
                       source_file=f"solucao_{'facil' if tier == 'small' else 'medio'}_qpu.json",
                       caveat="Raw QPU sample, 1000 reads, annealing time 50 us. "
                              "Same linear-price QUBO as the SA row. "
                              f"Parent file status: {qa.get('status')}.")
            qcells = [int(c) for c in qpu["selected_cells"]]
            attach_plan(qrec, problems[tier], qcells, float(qpu["objective_pure"]),
                        conflicts, f"{tier} QPU")
            qrec["p_opt_ub"] = p_opt_ub(qrec["p_opt"], int(qpu["num_reads"]))
            # Parent summary must match the raw file.
            for key, parent in (("objective_pure", qa.get("objective_pure")),
                                ("feasible_fraction", qa.get("feasible_fraction")),
                                ("p_opt_sampled", qa.get("p_opt_sampled"))):
                if parent is None or abs(float(parent) - float(qpu[key])) > 1e-12:
                    conflicts.append(f"{tier} QPU {key} differs between solucao and the raw QPU file")
            add(qrec)

    # kevin_reference. On large this is Fog-of-War exact chunks, not H*.
    for tier, sp in specs.items():
        kr = sp["sol"]["kevin_reference"]
        if tier == "large":
            add(row(
                tier="large", method="Fog of War + exact chunks",
                family="classical-heuristic", budget_encoding="native",
                backend="classical brute force inside the fog-of-war loop",
                n_runs=1, H=float(kr["exact_objective"]),
                source_file="solucao_dificil.json kevin_reference",
                caveat="kevin_reference.exact_objective = -1.8738 is the fog-of-war exact-chunk "
                       "result, NOT the exact optimum. H* is the MILP value. "
                       "No cell ids in this block, so this H is the reported rounded value. "
                       "The unrounded run is the exact row of results/large_benchmark.csv."))
        else:
            # Same cells as the enumeration. Record the reported rounded H as a check only.
            reported = float(kr["exact_objective"])
            if abs(reported - Hstar[tier]) > 1e-4:
                conflicts.append(
                    f"{tier} kevin_reference.exact_objective {reported} differs from recomputed H* "
                    f"{Hstar[tier]} by more than 1e-4")
            else:
                conflicts.append(
                    f"NOTE {tier} kevin_reference.exact_objective {reported} is a rounding of "
                    f"recomputed H* {Hstar[tier]}; not a separate run.")

    # --- classical_large.json methods that are not the shared optimum row
    cl_notes = {
        "milp_gurobi": ("MILP Gurobi", "Gurobi", True),
        "milp_highs": ("MILP HiGHS", "HiGHS", True),
        "miqp_gurobi": ("MIQP Gurobi", "Gurobi", False),
    }
    for key, (method, backend, certified_key) in cl_notes.items():
        block = classical[key]
        caveat = (f"certified={block['certified']}. Reported E={block['E']}. "
                  f"Lower bound={block['lower']}. Time={block['time']} s.")
        if key == "miqp_gurobi":
            caveat += " Not certified (lower bound is not equal to E)."
        rec = row(tier="large", method=method, family="classical-exact",
                  budget_encoding="native", backend=backend, n_runs=1,
                  seconds=float(block["time"]), source_file="results/classical_large.json",
                  caveat=caveat + " Cell ids are the shared optimum_cells, not stored per solver.")
        if abs(float(block["E"]) - H_large) <= 1e-4 and sorted(large_cells) == sorted(cpsat_cells):
            attach_plan(rec, problems["large"], sorted(large_cells), float(block["E"]),
                        conflicts, method)
        else:
            rec["H"] = float(block["E"])
            rec["caveat"] += " Plan not attached because E does not match the recomputed optimum."
            conflicts.append(f"{method} E does not match recomputed H*")
        add(rec)

    for key, method, encoding, caveat in (
        ("sa_hard", "SA hard budget (classical_large)", "hard",
         "Hard budget, flip and swap. hits/seeds is the fraction of runs whose returned "
         "energy matched H*, not a per-shot rate. No cell ids, so H is the reported best and was not recomputed."),
        ("sa_qubo", "SA on unbalanced-penalty QUBO (classical_large)", "unbalanced",
         "dwave-samplers on the unbalanced penalty, then a repair step if a sample breaks the budget. "
         "Separate from the linear-price SA in solucao_dificil.json. No cell ids; H is the reported best."),
    ):
        block = classical[key]
        hits, seeds = int(block["hits"]), int(block["seeds"])
        add(row(tier="large", method=method, family="classical-heuristic",
                budget_encoding=encoding, backend="src/classical_benchmarks.py",
                n_runs=seeds, H=float(block["best"]),
                p_opt=hits / seeds, p_feas=block["feasible_frac"],
                seconds=float(block["time_mean"]),
                source_file="results/classical_large.json",
                caveat=caveat + f" mean={block['mean']}, std={block['std']}, hits={hits}/{seeds}."))
    add(row(tier="large", method="greedy", family="classical-heuristic",
            budget_encoding="native", backend="src/classical_benchmarks.py",
            n_runs=1, H=float(classical["greedy"]["E"]),
            source_file="results/classical_large.json",
            caveat="No cell ids in the file, so this H was not recomputed."))

    # --- large_benchmark.csv : one group per solver, H = best reported, every run listed
    bench_rows = list(csv.DictReader((ROOT / "results" / "large_benchmark.csv").open()))
    bench_family = {
        "exact": ("Fog of War + exact chunks", "classical-heuristic", "native",
                  "Each chunk is classical brute force. The loop is not a certified global optimum."),
        "null": ("Fog of War + null model", "classical-heuristic", "unbalanced",
                 "BF-DCQO loop with the circuit removed. Not a quantum result."),
        "sa": ("SA on the whole map, budget enforced", "classical-heuristic", "hard",
               "Five whole-map runs in large_benchmark.csv. Not the linear-price SA."),
        "bfdcqo": ("Fog of War + BF-DCQO (Ket)", "gate-based-simulated", "unbalanced",
                   "Project BF-DCQO on the Ket simulator, not a QPU."),
    }
    grouped = defaultdict(list)
    for r in bench_rows:
        grouped[r["solver"]].append(r)
    for solver, items in grouped.items():
        method, fam, enc, note = bench_family[solver]
        Hs = [float(r["H"]) for r in items]
        best = min(Hs)
        winners = [r for r in items if float(r["H"]) == best]
        fields_ok = True
        for field in ("budget_used", "cells", "forest_pct_target", "flooded_forest_pct_target",
                      "wetland_pct_target", "grassland_pct_target"):
            vals = {r[field] for r in winners}
            if len(vals) != 1:
                fields_ok = False
                conflicts.append(
                    f"large_benchmark {solver}: runs tied at H={best} disagree on {field}: {vals}")
        rec = row(tier="large", method=method, family=fam, budget_encoding=enc,
                  backend="results/large_benchmark.csv", n_runs=len(items),
                  H=best, seconds=mean([r["seconds"] for r in items]),
                  source_file="results/large_benchmark.csv",
                  caveat=note + " H is the best reported value. Every run H: "
                  + ", ".join(r["run"] + ":" + r["H"] for r in items)
                  + ". No cell ids in this file (results/selected_cells.csv is missing), so H was not recomputed. "
                  + "seconds is the mean.")
        if fields_ok:
            w = winners[0]
            rec["budget_used"] = float(w["budget_used"])
            rec["n_cells"] = int(w["cells"])
            rec["pct_of_target"] = {
                "forest": float(w["forest_pct_target"]) / 100.0,
                "flooded_forest": float(w["flooded_forest_pct_target"]) / 100.0,
                "wetland": float(w["wetland_pct_target"]) / 100.0,
                "grassland": float(w["grassland_pct_target"]) / 100.0,
            }
            rec["caveat"] += " pct_of_target was divided by 100 because the CSV stores percent."
        if solver == "exact" and abs(best - float(dificil["kevin_reference"]["exact_objective"])) > 1e-3:
            conflicts.append("large_benchmark exact H and kevin_reference -1.8738 disagree beyond rounding")
        if abs(best - Hstar["large"]) <= 1e-4:
            rec["caveat"] += (" The reported H matches H* within 1e-4. Any leftover gap is the "
                              "CSV's rounding, and this H was not recomputed.")
        add(rec)

    # --- olp_large.csv toolkit fog-of-war
    olp_large = list(csv.DictReader((ROOT / "results" / "olp_large.csv").open()))
    olp_g = defaultdict(list)
    for r in olp_large:
        olp_g[r["solver"]].append(r)
    for solver, items in olp_g.items():
        Hs = [float(r["H"]) for r in items]
        best = min(Hs)
        winners = [r for r in items if float(r["H"]) == best]
        backend = {"BF-DCQO toolkit [ket]": "Ket simulator",
                   "BF-DCQO toolkit [qiskit]": "Qiskit Aer",
                   "BF-DCQO toolkit [qlm]": "myQLM on the OLP, not LNCC"}.get(solver, solver)
        rec = row(tier="large", method=solver + " fog-of-war",
                  family="gate-based-simulated", budget_encoding="unbalanced",
                  backend=backend, n_runs=len(items), H=best,
                  seconds=mean([r["seconds"] for r in items]),
                  source_file="results/olp_large.csv",
                  caveat="Toolkit BF-DCQO chunks, not the project solver. H is the best of the runs. "
                         "Every run H: " + ", ".join(r["run"] + ":" + r["H"] for r in items)
                         + ". The file has no cell ids, so H was not recomputed. seconds is the mean. "
                         "QLM here is myQLM, not LNCC. The cells column is a count, not ids.")
        pct_fields = ("budget_used", "cells", "forest_pct_target", "flooded_forest_pct_target",
                      "wetland_pct_target", "grassland_pct_target")
        agreed = True
        for field in pct_fields:
            if len({r[field] for r in winners}) != 1:
                agreed = False
                conflicts.append(
                    f"olp_large {solver}: runs tied at H={best} disagree on {field}")
        if agreed:
            w = winners[0]
            rec["budget_used"] = float(w["budget_used"])
            rec["n_cells"] = int(float(w["cells"]))
            rec["pct_of_target"] = {
                "forest": float(w["forest_pct_target"]) / 100.0,
                "flooded_forest": float(w["flooded_forest_pct_target"]) / 100.0,
                "wetland": float(w["wetland_pct_target"]) / 100.0,
                "grassland": float(w["grassland_pct_target"]) / 100.0,
            }
            rec["caveat"] += " budget_used and pct_of_target are taken from that best run. pct_of_target was divided by 100 because the CSV stores percent."
        add(rec)

    # --- per-shot CSVs (no whole-map H)
    def ingest_prob_csv(paths, tier_from_row=True, group_name=None, extra_caveat="", n_reads=None):
        buckets = defaultdict(list)
        for path in paths:
            for r in csv.DictReader(path.open()):
                tier = r["tier"] if tier_from_row else "large"
                key = (tier, r["solver"], group_name)
                buckets[key].append((path.name, r))
        for (tier, solver, gname), items in sorted(buckets.items()):
            rs = [r for _, r in items]
            sources = sorted({name for name, _ in items})
            p_opt_v = mean([r["p_opt"] for r in rs])
            p_near_v = mean([r["p_near"] for r in rs])
            p_feas_v = mean([r["p_feas"] for r in rs])
            gates, gdiff = unique_or_none([float(r["cnot_per_circuit"]) for r in rs
                                           if "cnot_per_circuit" in r and r["cnot_per_circuit"] != ""])
            secs = mean([r["seconds"] for r in rs if "seconds" in r])
            nshot = n_reads if n_reads is not None else shots_for(solver)
            caveat = extra_caveat
            if gname:
                caveat = (gname + ". " + caveat).strip()
            caveat += f" n_runs={len(rs)} is the number of seeds or chunks averaged. p_opt/p_near/p_feas/seconds are means of the file values."
            if gdiff:
                caveat += f" two-qubit gate counts disagree: {gdiff}."
                conflicts.append(f"{tier} {solver} {gname}: gate counts disagree {gdiff}")
            if nshot is None and solver not in EXACT_PROBABILITY and not solver.startswith("uniform random"):
                caveat += " N for the rule-of-three bound was not found in the producing script."
            elif nshot is None:
                caveat += " p_opt is an exact distribution (state probability or exhaustive uniform), not a hit count."
            fam = "classical-heuristic"
            enc = "linear-price-MU"
            if "hard budget" in solver:
                enc = "hard"
            if solver.startswith("uniform") or solver.startswith("SA"):
                fam = "classical-heuristic"
            elif solver.startswith("null"):
                fam = "classical-heuristic"
                enc = "unbalanced"
            elif "no penalty" in solver:
                enc = "native"
                fam = "gate-based-simulated"
            else:
                fam = "gate-based-simulated"
            if "BF-DCQO project" in solver or solver.startswith("null model"):
                enc = "unbalanced"
            rec = row(tier=tier, method=(solver if not gname else f"{solver} ({gname})"),
                      family=fam, budget_encoding=enc,
                      backend="Ket / Qiskit simulator" if fam == "gate-based-simulated" else "classical",
                      n_runs=len(rs), p_opt=p_opt_v, p_near=p_near_v, p_feas=p_feas_v,
                      two_qubit_gates=None if gdiff else gates, seconds=secs,
                      source_file=";".join(sources), caveat=caveat.strip())
            if p_opt_v is not None and nshot is not None and all(float(r["p_opt"]) == 0.0 for r in rs):
                # N is per run. Bound uses one run's sample size, noted as such.
                rec["p_opt_ub"] = 3.0 / nshot
                rec["caveat"] += f" Every averaged run has p_opt = 0. 95% upper bound 3/N with N={nshot} per run."
            elif p_opt_v == 0.0 and nshot is not None:
                rec["p_opt_ub"] = 3.0 / nshot
            add(rec)

    cmp_paths = [ROOT / "results" / f"cmp_small_{i}.csv" for i in range(3)]
    cmp_paths.append(ROOT / "results" / "cmp_medium_0.csv")
    ingest_prob_csv(
        cmp_paths,
        extra_caveat=("Per-shot study from scripts/quantum_compare.py. "
                      "The QUBO is the scratch benchmark model (ch4_bfdcqo_bench), "
                      "not the project objective used for H*. STATE.md says that model is "
                      "affine to the project objective on small and is not affine on medium "
                      "because of clipping. No whole-map H in these files."))
    ingest_prob_csv(
        [ROOT / "results" / "xy_k6_medium_0.csv"],
        extra_caveat="Fixed-k XY mixer at k=6. No seconds column in the file. No whole-map H.")

    # large chunk comparisons, split the way LARGE_COMPARE.md splits them
    chunk_rows = defaultdict(list)
    for path in sorted((ROOT / "results").glob("large_cmp_*.csv")):
        for r in csv.DictReader(path.open()):
            chunk_rows[r["chunk_row"]].append((path.name, r))
    present_chunks = set(chunk_rows)
    for gname, wanted in CHUNK_GROUPS.items():
        if not wanted <= present_chunks and wanted - present_chunks:
            conflicts.append(f"large chunk group {gname} missing rows {sorted(wanted - present_chunks)}")
        subset_paths_rows = []
        # rebuild via a temporary approach: call ingest on filtered dicts written in memory
        buckets = defaultdict(list)
        for crow, items in chunk_rows.items():
            if crow not in wanted:
                continue
            for name, r in items:
                buckets[r["solver"]].append(r)
                buckets[r["solver"]].__dict__ if False else None
        for solver, rs in sorted(buckets.items()):
            # de-duplicate byte-identical logical rows from _all and _backends
            sigs = []
            uniq = []
            for r in rs:
                sig = tuple(r.get(k, "") for k in ("chunk_row", "solver", "p_opt", "seconds", "cnot_per_circuit"))
                if sig in sigs:
                    continue
                sigs.append(sig)
                uniq.append(r)
            if len(uniq) != len(rs):
                skipped.append({
                    "skipped": f"duplicate logical rows for {solver} in {gname}",
                    "identical_to": "another large_cmp csv row",
                    "sha256": None,
                })
            p_opt_v = mean([r["p_opt"] for r in uniq])
            nshot = shots_for(solver)
            fam = "classical-heuristic" if solver.startswith(("uniform", "SA", "null")) else "gate-based-simulated"
            enc = "hard" if "hard budget" in solver else (
                "unbalanced" if ("project" in solver or solver.startswith("null")) else (
                    "native" if "no penalty" in solver or solver.startswith("uniform") else "linear-price-MU"))
            gates, gdiff = unique_or_none([float(r["cnot_per_circuit"]) for r in uniq])
            caveat = (f"{gname}. Mean over {len(uniq)} chunk rows. "
                      "p_opt is the probability of the chunk optimum, not of the whole-map optimum. "
                      "No whole-map H. "
                      + ("Gate counts differ within the group. " if gdiff else ""))
            if nshot is None:
                caveat += "p_opt is an exact distribution, not a hit count."
            rec = row(tier="large", method=f"{solver} ({gname})",
                      family=fam, budget_encoding=enc,
                      backend="simulator or classical, see method name",
                      n_runs=len(uniq), p_opt=p_opt_v,
                      p_near=mean([r["p_near"] for r in uniq]),
                      p_feas=mean([r["p_feas"] for r in uniq]),
                      two_qubit_gates=None if gdiff else gates,
                      seconds=mean([r["seconds"] for r in uniq]),
                      source_file="results/large_cmp_*.csv",
                      caveat=caveat)
            if nshot is not None and all(float(r["p_opt"]) == 0.0 for r in uniq):
                rec["p_opt_ub"] = 3.0 / nshot
                rec["caveat"] += f" 95% upper bound 3/N with N={nshot} per chunk."
            add(rec)

    # ket SA
    for path in (ROOT / "results" / "ket_sa_small.csv", ROOT / "results" / "ket_sa_medium.csv"):
        for r in csv.DictReader(path.open()):
            enc = {"lagrange": "linear-price-MU", "slack": None}.get(r["encoding"])
            if enc is None:
                conflicts.append(
                    f"{path.name} {r['solver']}: encoding '{r['encoding']}' is not one of "
                    "native/hard/linear-price-MU/unbalanced; left blank")
            n = int(float(r["runs"]))
            p = float(r["p_opt"])
            add(row(tier=r["tier"], method=r["solver"], family="classical-heuristic",
                    budget_encoding=enc, backend="ket.qulib.simulated_annealing",
                    n_runs=n, p_opt=p, p_near=float(r["p_near"]), p_feas=float(r["p_feas"]),
                    p_opt_ub=p_opt_ub(p, n), seconds=float(r["wall_seconds"]),
                    source_file=str(path.relative_to(ROOT)),
                    caveat=f"encoding column in the file is '{r['encoding']}'. "
                           f"A_or_mu={r['A_or_mu']}. p_opt is hits over runs={n}. "
                           "No plan, so no H. Slack rows are not a linear price."))

    # hubo: split BF-DCQO and SA, one power at a time, mean over seeds
    hubo = list(csv.DictReader((ROOT / "results" / "hubo_small.csv").open()))
    by_p = defaultdict(list)
    for r in hubo:
        by_p[r["p"]].append(r)
    for p, items in sorted(by_p.items(), key=lambda kv: int(kv[0])):
        ranks = {r["rank_opt"] for r in items}
        mus = {r["mu"] for r in items}
        if len(ranks) != 1:
            conflicts.append(f"hubo p={p} rank_opt disagrees across seeds: {ranks}")
        enc = "linear-price-MU" if p == "1" else None
        if enc is None:
            conflicts.append(f"hubo p={p} is a higher-power penalty, not one of the four budget encodings; left blank")
        caveat = (f"Power p={p}, mu values {sorted(mus)}. rank_opt in the file: {sorted(ranks)}. "
                  "This mu is the hubo grid, not the pipeline MU in solucao_facil.json. "
                  "No plan, so no H.")
        add(row(tier="small", method=f"HUBO p={p} BF-DCQO",
                family="gate-based-simulated", budget_encoding=enc,
                backend="Ket simulator", n_runs=len(items),
                p_opt=mean([r["bf_p_opt"] for r in items]),
                p_near=mean([r["bf_p_near"] for r in items]),
                p_feas=mean([r["bf_p_feas"] for r in items]),
                two_qubit_gates=float(items[0]["cd_two_qubit_gates"]),
                seconds=mean([r["secs"] for r in items]),
                source_file="results/hubo_small.csv",
                caveat=caveat + " p_opt is bf_p_opt (exact state probability)."))
        add(row(tier="small", method=f"HUBO p={p} SA on the same penalty",
                family="classical-heuristic", budget_encoding=enc,
                backend="classical", n_runs=len(items),
                p_opt=mean([r["sa_same_p_opt"] for r in items]),
                p_feas=mean([r["sa_same_p_feas"] for r in items]),
                source_file="results/hubo_small.csv",
                caveat=caveat + " p_opt is sa_same_p_opt. N for that rate is not in the CSV."))

    # olp_solve.csv. Header is short one field; the writer of OLP_SUMMARY names the extra field.
    olp_lines = list(csv.reader((ROOT / "results" / "olp_solve.csv").open()))
    head, body = olp_lines[0], olp_lines[1:]
    if any(len(r) != len(head) for r in body):
        conflicts.append(
            "results/olp_solve.csv has more fields than its header. "
            "scripts/olp_summary.py names the extra field last_iter_p_near. "
            "That value is not given its own column here.")
    width = max(len(r) for r in body)
    head = head + ["last_iter_p_near"][: max(0, width - len(head))]
    olp_recs = [dict(zip(head, r + [""] * (len(head) - len(r)))) for r in body]
    og = defaultdict(list)
    for r in olp_recs:
        og[(r["tier"], r["solver"])].append(r)
    for (tier, solver), items in sorted(og.items()):
        fam = "classical-heuristic" if solver.startswith("SA") else "gate-based-simulated"
        enc = "hard" if "budget enforced" in solver else "linear-price-MU"
        backend = "classical" if fam == "classical-heuristic" else solver
        add(row(tier=tier, method=solver + " (OLP)",
                family=fam, budget_encoding=enc, backend=backend,
                n_runs=len(items),
                p_opt=mean([r["p_opt"] for r in items]),
                p_near=mean([r["p_near"] for r in items]),
                p_feas=mean([r["p_feas"] for r in items]),
                seconds=mean([r["seconds"] for r in items]),
                source_file="results/olp_solve.csv",
                caveat="Mean over seeds. Scratch/toolkit circuit, same caveat as cmp_*.csv: "
                       "not the project objective used for H*. No whole-map H. "
                       "QLM is myQLM on the OLP, not LNCC. "
                       + ("p_opt is an exact state probability." if "BF-DCQO" in solver else
                          "SA N=10000 restarts per the OLP summary label.")))

    # Notebook that still has no saved numbers: MILP-L1 baseline, source only.
    nb_noslack = ROOT / "notebooks" / "team_qaoa_cvar_no_slack.ipynb"
    if nb_noslack.exists():
        nb = json.loads(nb_noslack.read_text(encoding="utf-8"))
        text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        saved = [o for c in nb["cells"] for o in (c.get("outputs") or [])
                 if o.get("output_type") == "stream" and "".join(o.get("text") or []).strip()
                 and "Collecting " not in "".join(o.get("text") or [])]
        add(row(
            tier="large",
            method="MILP-L1 + greedy local search, not exact",
            family="classical-heuristic", budget_encoding="native",
            backend="notebook source, not executed",
            n_runs=None, source_file=nb_noslack.name,
            caveat=f"{nb_noslack.name} defines solve_classical_large_baseline (MILP on an L1 deficit "
                   "plus a greedy 1-flip search) and marks it exact=False. "
                   + ("Saved outputs contain no plan, so this row has no H. " if not saved else
                      "Saved stream outputs were not a plan summary, so this row has no H. ")
                   + ("The source enumerates 2^chunk plans inside the loop to calibrate MU."
                      if "mu" in text.lower() and ("2 **" in text or "1 << " in text) else
                      "MU calibration by chunk enumeration was not confirmed in the source text.")))

    # Section-5 notebook: read saved output only. Do not execute it.
    nb_path = ROOT / "notebooks" / "team_qaoa_cvar_with_section5.ipynb"
    if nb_path.exists():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        streams = []
        sources = []
        for c in nb["cells"]:
            src = "".join(c.get("source") or [])
            sources.append(src)
            for o in c.get("outputs") or []:
                if o.get("output_type") == "stream":
                    streams.append("".join(o.get("text") or []))
        blob = "\n".join(streams)
        summary = re.search(
            r"Tempo QAOA \((\d+) evals\): ([0-9.]+) s\n"
            r"Tempo Clássico \[([^\]]+)\]: ([0-9.]+) s\n"
            r"Taxa de factibilidade final nos shots: ([0-9.]+)%\n"
            r"Melhor energia viável QAOA: ([-0-9.]+)\n"
            r"Melhor energia viável Clássico: ([-0-9.]+)\n"
            r"[\s\S]*?QAOA\s+-> Células: \d+ \[([0-9, ]+)\]"
            r"[\s\S]*?Clássico-> Células: \d+ \[([0-9, ]+)\]",
            blob)
        tier_m = re.search(
            r"base_path\s*=\s*[\"'][^\"']*data/amazon/(small|medium|large)",
            "\n".join(sources))
        if summary is None or tier_m is None:
            conflicts.append(
                "section-5 notebook has no parseable saved plan summary, so no H was taken from it.")
        else:
            n_eval, q_sec, classic_method, c_sec, feas_pct, q_rep, c_rep, q_ids, c_ids = summary.groups()
            tier = tier_m.group(1)
            slack_m = re.search(r"n_slack_bits\s*=\s*(\d+)", "\n".join(sources))
            slack_n = int(slack_m.group(1)) if slack_m else None
            plans = (
                ("CVaR-QAOA (notebook, slack qubits)", "gate-based-simulated", None,
                 [int(x) for x in q_ids.split(",")], float(q_rep), float(q_sec),
                 float(feas_pct) / 100.0, int(n_eval)),
                ("greedy cost-benefit (notebook), not exact", "classical-heuristic", "hard",
                 [int(x) for x in c_ids.split(",")], float(c_rep), float(c_sec),
                 None, 1),
            )
            for method, fam, enc, cells, reported, seconds, p_feas, n_runs in plans:
                if enc is None:
                    conflicts.append(
                        f"{method}: notebook uses {slack_n} slack qubits for the budget, "
                        "not one of native/hard/linear-price-MU/unbalanced; encoding left blank")
                rec = row(tier=tier, method=method, family=fam, budget_encoding=enc,
                          backend="PennyLane CVaR-QAOA, saved Colab output" if "QAOA" in method
                          else classic_method,
                          n_runs=n_runs, p_feas=p_feas, seconds=seconds,
                          source_file="notebooks/team_qaoa_cvar_with_section5.ipynb",
                          caveat="Saved output only; the notebook was not executed again. "
                                 f"The printed energy {reported} is the notebook QUBO"
                                 + (f" with {slack_n} slack qubits" if slack_n else "")
                                 + ", not the project H. H below is recomputed on this tier's objective. "
                                 "Section 5 of this notebook has no saved numeric output. "
                                 "The printed budget and hectare totals are not copied here.")
                try:
                    attach_plan(rec, problems[tier], cells, None, conflicts, method)
                except KeyError as exc:
                    conflicts.append(f"{method}: saved cell ids are not free cells of {tier}: {exc}")
                    add(rec)
                    continue
                if abs(reported - rec["H"]) > 1e-4:
                    conflicts.append(
                        f"{method}: notebook energy {reported} differs from recomputed project H "
                        f"{rec['H']} by {abs(reported - rec['H'])}. "
                        "Left as a conflict: the notebook objective is not the project objective.")
                    rec["caveat"] += f" Printed energy {reported} was not used as H."
                add(rec)

    # project_state.md is a rounded write-up. Check it against the CSVs; do not replace them.
    state_path = INP / "project_state.md"
    if state_path.exists():
        prose = state_path.read_text(encoding="utf-8")
        line = re.search(
            r"classical SA on the whole map ([-\d.]+) \(mean of (\d+); best ([-\d.]+)\), "
            r"exact chunks ([-\d.]+), null model \(no circuit\) ([-\d.]+), "
            r"project BF-DCQO ([-\d.]+), toolkit BF-DCQO ([-\d.]+) \((\d+) runs\), "
            r"Ket SA chunks ([-\d.]+) \((\d+) runs\)",
            prose)
        if line is None:
            conflicts.append("results/unified/inputs/project_state.md large-map sentence could not be parsed.")
        else:
            sa_mean_p, sa_n, sa_best_p, exact_p, null_p, proj_p, tool_p, tool_n, ket_p, ket_n = line.groups()
            bench = list(csv.DictReader((ROOT / "results" / "large_benchmark.csv").open()))
            by = defaultdict(list)
            for r in bench:
                by[r["solver"]].append(float(r["H"]))
            olp = list(csv.DictReader((ROOT / "results" / "olp_large.csv").open()))
            tool_h = [float(r["H"]) for r in olp]

            def close(prose_v, got, label):
                if abs(float(prose_v) - got) > 5e-4:
                    conflicts.append(
                        f"project_state.md {label} prints {prose_v}; the CSV value is {got}.")
                else:
                    conflicts.append(
                        f"NOTE project_state.md {label} {prose_v} matches the CSV at 3 decimals ({got}).")

            close(sa_mean_p, float(np.mean(by["sa"])), "SA mean")
            close(sa_best_p, min(by["sa"]), "SA best")
            if int(sa_n) != len(by["sa"]):
                conflicts.append(f"project_state.md SA run count {sa_n} != {len(by['sa'])} CSV rows")
            close(exact_p, min(by["exact"]), "exact chunks")
            close(null_p, float(np.mean(by["null"])), "null-model mean")
            close(proj_p, float(np.mean(by["bfdcqo"])), "project BF-DCQO mean")
            close(tool_p, float(np.mean(tool_h)), "toolkit BF-DCQO mean")
            if int(tool_n) != len(tool_h):
                conflicts.append(
                    f"project_state.md toolkit run count {tool_n} != {len(tool_h)} olp_large rows")
            if not (ROOT / "results" / "selected_plans.csv").exists():
                add(row(
                    tier="large", method="Ket SA chunks",
                    family="classical-heuristic", budget_encoding=None,
                    backend="ket.qulib.simulated_annealing", n_runs=int(ket_n),
                    H=float(ket_p), source_file="results/unified/inputs/project_state.md",
                    caveat="Rounded figure from project_state.md only. No run file and no cell ids, "
                           "so H was not recomputed."))
                conflicts.append(
                    "Ket SA chunks H is only in results/unified/inputs/project_state.md. No CSV or cell list was found.")
            else:
                conflicts.append(
                    f"NOTE project_state.md Ket SA chunks {ket_p} is the 3-decimal rounding of "
                    "results/selected_plans.csv. The row uses the recomputed plan.")
        med = re.search(
            r"\| Classical SA, budget enforced \| ([0-9.]+) \|\n"
            r"\| BF-DCQO, all iterations \| ([0-9.]+) \|\n"
            r"\| Ket SA, tuned \(56 runs\) \| ([0-9.]+) \|\n"
            r"\| Uniform random \| ([0-9.eE+-]+) \|",
            prose)
        if med:
            cmp_m = [r for r in csv.DictReader((ROOT / "results" / "cmp_medium_0.csv").open())]
            want = {
                "SA restarts (hard budget)": float(med.group(1)),
                "BF-DCQO (10 iterations)": float(med.group(2)),
                "uniform random": float(med.group(4)),
            }
            for solver, prose_v in want.items():
                hits = [float(r["p_opt"]) for r in cmp_m if r["solver"] == solver]
                if len(hits) != 1:
                    conflicts.append(f"project_state.md medium {solver}: expected one cmp row, found {len(hits)}")
                elif abs(hits[0] - prose_v) > max(5e-4, 0.02 * abs(prose_v)):
                    conflicts.append(
                        f"project_state.md medium {solver} prints {prose_v}; cmp_medium_0.csv has {hits[0]}.")
                else:
                    conflicts.append(
                        f"NOTE project_state.md medium {solver} {prose_v} matches cmp_medium_0.csv ({hits[0]}).")
        if "about 6 %" in prose or "about 6%" in prose:
            conflicts.append(
                "NOTE project_state.md says small Ket SA is about 6% worse in H. "
                "The exported plan is now recomputed; its gap_rel is (H - H*) / |H*| on the small row.")

    # olp_timing and large_chunks and the markdown summaries are not extra measurements.
    conflicts.append(
        "results/OLP_SUMMARY.md, results/LARGE_COMPARE.md and STATE.md are derived write-ups. "
        "Numeric rows come from the CSVs and JSON they cite, not from those prose tables.")
    conflicts.append(
        "results/olp_timing.csv is circuit-timing only (no plan, no H). Not given a result row.")
    conflicts.append(
        "results/large_chunks.csv records per-chunk H_opt of the exact fog-of-war run, not a whole-map plan. "
        "Not given a result row. The 'selected' column is a boolean, not cell ids.")
    plans_path = ROOT / "results" / "selected_plans.csv"
    cells_path = ROOT / "results" / "selected_cells.csv"
    if not plans_path.exists() or not cells_path.exists():
        conflicts.append(
            "results/selected_cells.csv is missing, so large_benchmark and olp_large plans cannot be recomputed.")
    else:
        grouped_ids = defaultdict(list)
        for r in csv.DictReader(cells_path.open()):
            grouped_ids[(r["size"], r["method"])].append(int(r["cell_id"]))
        for p in csv.DictReader(plans_path.open()):
            ids = sorted(int(x) for x in p["cell_ids"].split(";") if x)
            long_ids = sorted(grouped_ids.get((p["size"], p["method"]), []))
            if long_ids != ids:
                conflicts.append(
                    f"selected_cells.csv ids for {p['size']} {p['method']} differ from selected_plans.csv")
                continue
            tier = p["size"]
            reported = float(p["H"])
            name = p["method"]
            if name == "exact optimum":
                if set(ids) != set(star_cells[tier]):
                    conflicts.append(
                        f"selected_plans {tier} exact optimum cells {ids} != recomputed {sorted(star_cells[tier])}")
                elif abs(reported - Hstar[tier]) > 1e-4:
                    conflicts.append(
                        f"selected_plans {tier} exact optimum H {reported} differs from recomputed H* {Hstar[tier]}")
                else:
                    conflicts.append(
                        f"NOTE selected_plans {tier} exact optimum matches the recomputed cells and H* "
                        f"at the file's rounding ({reported}).")
                continue
            if name == "Fog of War, exact chunks":
                hits = [r for r in rows if r["method"] == "Fog of War + exact chunks"
                        and r["source_file"] == "results/large_benchmark.csv"]
                if len(hits) != 1:
                    conflicts.append(f"expected one large_benchmark exact row to attach cells, found {len(hits)}")
                    continue
                rec = hits[0]
                attach_plan(rec, problems[tier], ids, reported, conflicts, name)
                fill_gap(rec, Hstar[tier])
                rec["source_file"] = "results/large_benchmark.csv; results/selected_plans.csv"
                rec["caveat"] = ("Cell ids from results/selected_plans.csv. "
                                 "H is recomputed on the large objective. "
                                 "This is Fog of War with exact chunks, not the certified optimum.")
                continue
            family = "classical-heuristic"
            encoding = "linear-price-MU"
            backend = "src/config.py"
            method = name
            caveat = ("Plan from results/selected_plans.csv. H is recomputed. "
                      "The file's H is the reported value and is checked against the recomputation.")
            if name.startswith("Ket SA"):
                method = "Ket SA, best of 56 runs" if tier != "large" else "Fog of War + Ket SA chunks"
                backend = "ket.qulib.simulated_annealing, encoding lagrange"
                caveat += " Budget encoding is the Lagrange price in src/config.py KET_SA."
            elif name.startswith("BF-DCQO toolkit"):
                method = "BF-DCQO toolkit, best feasible sample"
                family = "gate-based-simulated"
                backend = "toolkit BF-DCQO, linear price MU"
                caveat += " Shots and iterations are src/config.py BF_TOOLKIT. Not the project unbalanced penalty."
            elif name.startswith("Fog of War, BF-DCQO"):
                method = "Fog of War + BF-DCQO project (one exported plan)"
                family = "gate-based-simulated"
                encoding = "unbalanced"
                backend = "src/bf_dcqo.py via Fog of War"
                caveat += (" One plan. Ket's sampler ignores the seed, so this is not the best of "
                           "the five large_benchmark.csv runs and those runs still have no cell ids.")
            elif name.startswith("Fog of War, Ket SA"):
                method = "Fog of War + Ket SA chunks"
                backend = "ket.qulib.simulated_annealing, encoding lagrange"
            rec = row(tier=tier, method=method, family=family, budget_encoding=encoding,
                      backend=backend, n_runs=1, source_file="results/selected_plans.csv",
                      caveat=caveat)
            attach_plan(rec, problems[tier], ids, reported, conflicts, name)
            add(rec)
    if not (INP / "project_state.md").exists():
        conflicts.append("results/unified/inputs/project_state.md is missing.")
    if not (ROOT / "data" / "amazon" / "small" / "meta.json").exists():
        conflicts.append("data/amazon/small/meta.json is missing. Small budget and targets were read from solucao_facil.json and written only under results/unified/private/.")
    if not (ROOT / "data" / "amazon" / "medium" / "meta.json").exists():
        conflicts.append("data/amazon/medium/meta.json is missing. Medium budget and targets were read from solucao_medio.json and written only under results/unified/private/.")

    # Coverage check helper already called. Finish gaps for rows added before Hstar attach... already fill_gap in add().

    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)

    # Private: organisers' numbers and unclipped coverage. Not for the committed tables.
    private = {
        "why": "Small and medium budget and targets are the organisers' meta.json. They match the formulation blocks in solucao_facil.json and solucao_medio.json. They stay in this directory.",
        "tiers": {},
    }
    for tier, sp in specs.items():
        private["tiers"][tier] = {
            "meta_source": sp["meta_source"],
            "budget": sp["meta"]["budget"],
            "targets": sp["meta"]["targets"],
            "mu_pipeline": sp["mu"],
            "beta": sp["beta"],
            "gamma": sp["gamma"],
            "clip": sp["clip"],
        }
    for tier in ("small", "medium"):
        private["tiers"][tier]["enumeration"] = {
            k: enums[tier][k] for k in enums[tier] if k != "cells"
        }
        private["tiers"][tier]["enumeration"]["cells"] = enums[tier]["cells"]
    plan_costs = []
    for rec in rows:
        if rec.get("cells") and rec["tier"] in problems:
            cells = [int(c) for c in str(rec["cells"]).split(";") if c]
            plan_costs.append({
                "tier": rec["tier"], "method": rec["method"],
                "cost": problems[rec["tier"]].spent(problems[rec["tier"]].mask(cells)),
                "budget": problems[rec["tier"]].B,
                "deficit_unclipped": rec.get("_deficit_unclipped"),
            })
    private["plan_costs"] = plan_costs
    (PRIVATE / "budgets_targets_costs.json").write_text(json.dumps(private, indent=2), encoding="utf-8")

    public_rows = []
    for rec in rows:
        pub = {}
        for c in COLUMNS:
            v = rec.get(c)
            if c in ("deficit_closed_frac", "pct_of_target") and isinstance(v, dict):
                pub[c] = {h: v[h] for h in HABS}
            else:
                pub[c] = v
        public_rows.append(pub)

    def csv_cell(v):
        if isinstance(v, dict):
            return jcompact(v)
        if isinstance(v, bool):
            return "true" if v else "false"
        return fnum(v) if not isinstance(v, str) else v

    with (OUT / "unified_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for pub in public_rows:
            w.writerow({c: csv_cell(pub.get(c)) for c in COLUMNS})

    payload = {
        "H_star": Hstar,
        "optimum_cells": {k: list(v) for k, v in star_cells.items()},
        "note": "H is not comparable across tiers. gap_abs = H - H*, gap_rel = gap_abs / |H*|. "
                "Small and medium H* were recomputed by enumeration. Large H* was recomputed from "
                "the MILP cell ids in results/classical_large.json.",
        "enumeration": {
            tier: {k: enums[tier][k] for k in
                   ("n_plans", "n_feasible", "H_star", "cells", "penalty_min_cells",
                    "penalty_min_feasible", "rank_of_true_optimum", "mu")}
            for tier in ("small", "medium")
        },
        "skipped_byte_identical": skipped,
        "missing_inputs": missing,
        "conflicts": conflicts,
        "rows": public_rows,
    }
    (OUT / "unified_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(payload, public_rows)
    write_figures(public_rows)
    print(f"rows {len(public_rows)}")
    print(f"H* small {Hstar['small']} cells {star_cells['small']}")
    print(f"H* medium {Hstar['medium']} cells {star_cells['medium']}")
    print(f"H* large {Hstar['large']} cells {len(star_cells['large'])}")
    for tier in ("small", "medium"):
        en = enums[tier]
        print(f"penalty {tier} cells {en['penalty_min_cells']} feasible {en['penalty_min_feasible']} "
              f"rank {en['rank_of_true_optimum']} of {en['n_plans']}")
    print(f"conflicts {len(conflicts)} missing {len(missing)} skipped {len(skipped)}")


def _check_coverage(rec, reported, conflicts, label):
    got = rec.get("deficit_closed_frac") or {}
    for h, v in reported.items():
        if h not in got or got[h] is None:
            conflicts.append(f"{label} coverage missing recomputed value for {h}")
            continue
        if abs(float(v) - float(got[h])) > 1e-4:
            # solucao rounds to 4 decimals. Flag only beyond that plus the 1e-4 rule.
            if abs(float(v) - float(got[h])) > 5e-4:
                conflicts.append(
                    f"{label} habitat_coverage {h}: reported {v}, recomputed clipped deficit {got[h]}")


def write_report(payload, rows):
    def fmt(x, nd=4):
        if x is None or x == "":
            return "—"
        if isinstance(x, bool):
            return "yes" if x else "no"
        return f"{float(x):.{nd}g}"

    def whole(r):
        return r.get("H") not in (None, "")

    lines = []
    lines.append("# Challenge 4 unified results")
    lines.append("")
    lines.append("H is not comparable across tiers. "
                 "gap_abs = H − H\\* and gap_rel = gap_abs / |H\\*|. "
                 "Budget is a fraction of B. "
                 "deficit_closed_frac is the share of the remaining deficit closed, clipped at 1. "
                 "pct_of_target is (already protected + hectares we add) / the total target. "
                 "The two are never mixed. "
                 "Full precision and every per-shot row are in `unified_results.csv`.")
    lines.append("")
    lines.append("## Reference optima, recomputed")
    lines.append("")
    lines.append("| tier | H* | cells | how |")
    lines.append("|---|---:|---|---|")
    for tier in ("small", "medium", "large"):
        cells = payload["optimum_cells"][tier]
        how = "enumeration of every plan" if tier != "large" else "MILP cells, energy recomputed; CP-SAT plan matches"
        lines.append(f"| {tier} | {payload['H_star'][tier]:.6f} | {', '.join(str(c) for c in cells)} | {how} |")
    lines.append("")
    lines.append("Small |H*| is only 0.138, so a small gap_abs is a large gap_rel. Both are in the CSV.")
    lines.append("")

    def table(tier):
        lines.append(f"## {tier}")
        lines.append("")
        lines.append("| method | H | gap_rel | budget used | feasible | p_opt |")
        lines.append("|---|---:|---:|---:|---|---:|")
        subset = [r for r in rows if r["tier"] == tier and whole(r)]
        # Keep the table to whole-map energies so the report stays within two pages.
        for r in subset:
            lines.append("| {method} | {H} | {g} | {b} | {f} | {p} |".format(
                method=r["method"],
                H=fmt(r.get("H"), 6),
                g=fmt(r.get("gap_rel"), 4),
                b=fmt(r.get("budget_used"), 4),
                f="yes" if r.get("feasible") is True else ("no" if r.get("feasible") is False else "—"),
                p=fmt(r.get("p_opt"), 3),
            ))
        nshot = sum(1 for r in rows if r["tier"] == tier and not whole(r))
        lines.append("")
        lines.append(f"Per-shot rows for this tier, with no whole-map H: {nshot}. They are in the CSV.")
        lines.append("")

    for tier in ("small", "medium", "large"):
        table(tier)

    lines.append("## Penalty duality, small and medium")
    lines.append("")
    lines.append("Enumerated E + MU·cost/B with the pipeline MU. "
                 "The penalty minimum is not the constrained optimum.")
    lines.append("")
    lines.append("| tier | penalty-min cells | feasible | rank of true optimum |")
    lines.append("|---|---|---|---:|")
    for tier in ("small", "medium"):
        en = payload["enumeration"][tier]
        lines.append("| {t} | {c} | {f} | {r} of {n} |".format(
            t=tier, c=", ".join(str(x) for x in en["penalty_min_cells"]),
            f="yes" if en["penalty_min_feasible"] else "no",
            r=en["rank_of_true_optimum"], n=en["n_plans"]))
    lines.append("")
    lines.append("## Caveats")
    lines.append("")
    lines.append("- The large SA row in `solucao_dificil.json` uses a linear price and is not the strength of SA. "
                 "The hard-budget and unbalanced-penalty SA rows from `classical_large.json`, and the whole-map SA in `large_benchmark.csv`, are separate.")
    lines.append("- `kevin_reference.exact_objective = -1.8738` on large is Fog of War + exact chunks, not H\\*.")
    lines.append("- The no-slack notebook's large baseline is MILP-L1 + greedy local search, not exact, and that file has no saved plan. "
                 "The section-5 notebook's saved run is medium CVaR-QAOA with slack qubits plus a greedy fill; "
                 "its printed energy is not the project H. H in the table is recomputed.")
    lines.append("- Gate-model probabilities in `cmp_*.csv` and `olp_solve.csv` use the scratch benchmark QUBO, not the project objective behind H\\*.")
    lines.append("- QLM means myQLM on the OLP, not LNCC. BF-DCQO rows are a simulator, not a QPU.")
    lines.append("- Where a file has several runs and no cell list, H in the table is the best reported value. Every run is listed in the CSV caveat.")
    lines.append("- A method with 0 hits out of N reads has p_opt_ub = 3/N in the CSV. Exact state probabilities are not given that bound.")
    lines.append("")
    lines.append("## Conflicts and missing values")
    lines.append("")
    if payload["missing_inputs"]:
        lines.append("Missing inputs:")
        for m in payload["missing_inputs"]:
            lines.append(f"- `{m}`")
        lines.append("")
    if payload["skipped_byte_identical"]:
        lines.append("Byte-identical files skipped:")
        for s in payload["skipped_byte_identical"]:
            lines.append(f"- `{s['skipped']}` identical to `{s['identical_to']}`")
        lines.append("")
    lines.append("Conflicts and unresolved gaps:")
    for c in payload["conflicts"]:
        lines.append(f"- {c}")
    lines.append("")
    lines.append("Figures: `fig_gap_by_method.png`, `fig_budget_used.png`, `fig_feasible_qpu_vs_sa.png`.")
    text = "\n".join(lines) + "\n"
    # Two pages is a reading constraint, not a reason to drop the conflict list.
    (OUT / "UNIFIED_REPORT.md").write_text(text, encoding="utf-8")


def write_figures(rows):
    whole = [r for r in rows if r.get("H") not in (None, "") and r.get("gap_rel") not in (None, "")]
    # Drop the pure duplicate MILP solver rows from the chart if they share H* with the certified row,
    # but keep them if the user wants every method. Plot every whole-map row; labels are the method.
    tiers = ["small", "medium", "large"]
    colors = {"small": "#0072B2", "medium": "#E69F00", "large": "#009E73"}

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 6.2), sharex=False)
    for ax, tier in zip(axes, tiers):
        subset = [r for r in whole if r["tier"] == tier]
        subset.sort(key=lambda r: float(r["gap_rel"]))
        labels = [r["method"][:42] for r in subset]
        vals = [float(r["gap_rel"]) for r in subset]
        ax.barh(range(len(vals)), vals, color=colors[tier])
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.axvline(0, color="#1F2328", lw=0.8)
        ax.set_title(tier)
        ax.set_xlabel("gap_rel = (H − H*) / |H*|")
    fig.suptitle("Gap to this tier's own optimum (lower is better). Not comparable across panels.")
    fig.tight_layout()
    fig.savefig(OUT / "fig_gap_by_method.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 6.2))
    for ax, tier in zip(axes, tiers):
        subset = [r for r in whole if r["tier"] == tier and r.get("budget_used") not in (None, "")]
        subset.sort(key=lambda r: float(r["budget_used"]))
        labels = [r["method"][:42] for r in subset]
        vals = [float(r["budget_used"]) for r in subset]
        ax.barh(range(len(vals)), vals, color=colors[tier])
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlim(0, 1.05)
        ax.axvline(1.0, color="#1F2328", lw=0.8, ls="--")
        ax.set_title(tier)
        ax.set_xlabel("budget used / B")
    fig.suptitle("Budget used. The dashed line is B. The large linear-price SA is the short bar.")
    fig.tight_layout()
    fig.savefig(OUT / "fig_budget_used.png", dpi=140)
    plt.close(fig)

    # Only the paired experiment: pipeline SA and the QPU that samples the same linear-price QUBO.
    # Chunk-level "SA restarts (hard budget)" rows are a different study and are not averaged in.
    wanted = []
    for r in rows:
        name = r["method"]
        if r.get("p_feas") in (None, ""):
            continue
        if name == "D-Wave QPU":
            wanted.append((r, "QPU, same linear-price QUBO"))
        elif name == "SA with linear price MU":
            wanted.append((r, "SA, same linear-price QUBO"))
    series = ["SA, same linear-price QUBO", "QPU, same linear-price QUBO"]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(len(tiers))
    width = 0.36
    series_color = {"SA, same linear-price QUBO": "#0072B2", "QPU, same linear-price QUBO": "#E69F00"}
    for i, name in enumerate(series):
        ys = []
        for tier in tiers:
            hit = [float(r["p_feas"]) for r, lab in wanted if r["tier"] == tier and lab == name]
            # More than one row would be two different experiments. Leave the bar empty.
            ys.append(hit[0] if len(hit) == 1 else np.nan)
        ax.bar(x + (i - 0.5) * width, ys, width, label=name, color=series_color[name])
    ax.set_xticks(x)
    ax.set_xticklabels(tiers)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("feasible fraction of reads")
    ax.set_title("QPU vs SA on the same linear-price QUBO. Large QPU was not run.")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_feasible_qpu_vs_sa.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
