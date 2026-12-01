"""Auditoria de planos / Plan auditing / Auditoría de planes.

PT: concentra todos os cálculos e verificações para terminal, notebook e mapas.
EN: centralize every calculation and check for terminal, notebook and maps.
ES: centraliza todos los cálculos y verificaciones para terminal, notebook y mapas.

A formulação padrão tem metas duras, custo e conectividade; a antiga formulação
suave permanece disponível apenas quando o modelo legado é fornecido.
The default has hard habitat targets and a cost-connectivity objective.
La formulación predeterminada tiene metas duras y objetivo de costo-conectividad.
"""

from __future__ import annotations

import json
import math
from typing import Sequence

from .data import Instance
from .formulation import (
    QUBOModel, bits_from_sample, build_qubo, evaluate_sample,
    ising_energy, qubo_to_ising, repaired_slack_sample,
)


def assess_plan(
    inst: Instance,
    cells: Sequence[int],
    model: QUBOModel | None = None,
    sample: dict | None = None,
    reported_energy: float | None = None,
    tolerance: float = 1e-7,
) -> dict:
    """PT: calcula hectares e executa todas as verificações de um plano.
    EN: calculate hectares and execute every verification for a plan.
    ES: calcula hectáreas y ejecuta todas las verificaciones de un plan.

    PT: ``sample`` deve ser fornecido quando se audita uma leitura de solver;
    sem ele, a folga mínima é construída para auditar os IDs manualmente.
    EN: provide ``sample`` when auditing a solver read; without it, minimum
    slack is constructed to audit manually supplied IDs.
    ES: proporcione ``sample`` al auditar una lectura; sin ella, se construye
    la holgura mínima para auditar IDs introducidos manualmente.
    """
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance positiva / positive tolerance / tolerancia positiva")
    if model is None:
        from .hard_targets import build_hard_target_qubo
        model = build_hard_target_qubo(inst)
    selected_list = [int(v) for v in cells]
    selected = set(selected_list)
    position = {cell: i for i, cell in enumerate(inst.cell_ids)}
    invalid = sorted(selected - set(position))
    unique_ids = len(selected) == len(selected_list)
    valid_ids = not invalid

    new_areas = [0.0] * inst.h
    if valid_ids:
        for cell in selected:
            i = position[cell]
            for h in range(inst.h):
                new_areas[h] += inst.areas[i][h]
    initial = list(inst.protected_areas)
    totals = [a + n for a, n in zip(initial, new_areas)]
    habitat_rows = []
    for h, name in enumerate(inst.habitats):
        met = totals[h] + tolerance * max(1.0, inst.targets[h]) >= inst.targets[h]
        habitat_rows.append({
            "habitat": name, "initial_protected_ha": initial[h],
            "new_selected_ha": new_areas[h], "total_protected_ha": totals[h],
            "target_ha": inst.targets[h],
            "remaining_ha": max(0.0, inst.targets[h] - totals[h]),
            "target_met": bool(met),
        })

    # PT: monta x a partir dos IDs. Se não há amostra, escolhe a folga que faz
    # u_Delta=0 sempre que o intervalo binário permitir.
    # EN: build x from IDs. Without a sample, choose slack giving u_Delta=0
    # whenever the binary range allows it.
    # ES: construye x desde los IDs. Sin muestra, elige holgura con u_Delta=0
    # siempre que el intervalo binario lo permita.
    x = [0] * inst.n
    if valid_ids:
        for cell in selected:
            x[position[cell]] = 1
    used_integer = sum(w * bit for w, bit in zip(model.weights, x))
    required_slack = model.integer_budget - used_integer
    max_slack = (1 << model.m) - 1
    slack_possible = 0 <= required_slack <= max_slack
    constructed_slack = min(max(required_slack, 0), max_slack)
    binary_ok = True
    sample_matches = True
    evaluation = None
    energy_consistent = False
    reported_consistent = None
    error = None
    try:
        if sample is not None:
            bits = bits_from_sample(sample, model.names)
            sample_matches = bits[:inst.n] == x
        elif getattr(model, "formulation_mode", "soft") == "hard_targets_cost_connectivity":
            raw = dict(zip(model.names, x + [0] * model.m))
            repair = repaired_slack_sample(model, raw)
            bits = bits_from_sample(repair["sample"], model.names) if repair else x + [0] * model.m
        else:
            y = [(constructed_slack >> k) & 1 for k in range(model.m)]
            bits = x + y
        evaluation = evaluate_sample(inst, model, dict(zip(model.names, bits)), reported_energy)
        h, j, offset = qubo_to_ising(model)
        spins = [2 * bit - 1 for bit in bits]
        ising = ising_energy(h, j, offset, spins)
        scale = max(1.0, abs(evaluation["energy_hamiltonian"]))
        energy_tolerance = tolerance * scale + 1e-12 * evaluation.get("energy_cancellation_scale", 0.0)
        energy_consistent = (
            abs(evaluation["energy_qubo"] - evaluation["energy_hamiltonian"]) <= energy_tolerance
            and abs(ising - evaluation["energy_hamiltonian"]) <= energy_tolerance
        )
        if reported_energy is not None:
            reported_consistent = abs(float(reported_energy) - evaluation["energy_qubo"]) <= energy_tolerance
    except (ValueError, TypeError) as exc:
        binary_ok = False
        error = str(exc)

    cost = sum(c for cell, c in zip(inst.cell_ids, inst.costs) if cell in selected) if valid_ids else None
    budget_original = bool(cost is not None and cost <= inst.budget + tolerance * max(1.0, inst.budget))
    budget_quantized = bool(evaluation and evaluation["quantized_exact"])
    checks = {
        "unique_cell_ids": bool(unique_ids),
        "valid_free_cell_ids": bool(valid_ids),
        "binary_variables": bool(binary_ok),
        "sample_matches_selected_cells": bool(sample_matches),
        "qubo_ising_hamiltonian_consistent": bool(energy_consistent),
    }
    hard_targets = getattr(model, "formulation_mode", "soft") == "hard_targets_cost_connectivity"
    all_targets = all(row["target_met"] for row in habitat_rows)
    if hard_targets:
        checks["original_habitat_targets"] = bool(all_targets)
        checks["quantized_habitat_equalities"] = bool(evaluation and evaluation["quantized_habitats_exact"])
        if model.params.enforce_budget:
            checks["original_budget"] = budget_original
            checks["quantized_budget_exact"] = budget_quantized
    else:
        checks["original_budget"] = budget_original
        checks["quantized_budget_exact"] = budget_quantized
    if reported_consistent is not None:
        checks["reported_solver_energy_consistent"] = bool(reported_consistent)
    all_hard = all(checks.values())
    return {
        "instance": inst.name, "tier": inst.tier, "formulation": getattr(model, "formulation_mode", "soft_habitat_legacy"),
        "selected_cells": sorted(selected), "invalid_cell_ids": invalid,
        "new_area_by_habitat": dict(zip(inst.habitats, new_areas)),
        "initial_protected_area_by_habitat": dict(zip(inst.habitats, initial)),
        "total_protected_area_by_habitat": dict(zip(inst.habitats, totals)),
        "habitats": habitat_rows,
        "total_new_selected_ha": float(sum(new_areas)),
        "total_initial_protected_ha": float(sum(initial)),
        "total_protected_ha": float(sum(totals)),
        "total_target_ha": float(sum(inst.targets)),
        "cost": float(cost) if cost is not None else None, "budget": inst.budget,
        "budget_enforced": bool(model.params.enforce_budget) if hard_targets else True,
        "budget_remaining": float(inst.budget - cost) if cost is not None else None,
        "integer_cost": int(used_integer), "integer_budget": model.integer_budget,
        "required_integer_slack": int(required_slack),
        "maximum_integer_slack": int(max_slack),
        "quantized_slack_possible": bool(slack_possible),
        "constraint_checks": checks,
        "all_hard_constraints_satisfied": bool(all_hard),
        "habitat_targets_met": sum(row["target_met"] for row in habitat_rows),
        "all_habitat_targets_met": bool(all_targets),
        "all_verifications_satisfied": bool(all_hard and all_targets),
        "evaluation": evaluation,
        "audit_error": error,
        "method_note": (
            "Metas de habitat são restrições duras; custo é minimizado e conectividade local maximizada. / Habitat targets are hard constraints; cost is minimized and local connectivity maximized. / Metas de hábitat son restricciones duras; el costo se minimiza y la conectividad local se maximiza."
            if hard_targets else
            "Modo legado: metas e conectividade são objetivos suaves; orçamento é restrição dura. / Legacy mode: targets and connectivity are soft; budget is hard. / Modo legado: metas y conectividad son objetivos suaves; presupuesto es duro."
        ),
    }


def compare_run_to_baseline(candidate: dict, baseline: dict, tolerance: float = 1e-9) -> dict:
    """PT: compara uma unidade de solver ao baseline exato da mesma instância.
    EN: compare one solver unit with the exact baseline of the same instance.
    ES: compara una unidad de solver con la línea base exacta de la misma instancia.

    gap_F = F_candidato - F_ótimo; gap_H = H_candidato - H_de_referência.
    gap_F = F_candidate - F_optimum; gap_H = H_candidate - H_reference.
    gap_F = F_candidato - F_óptimo; gap_H = H_candidato - H_referencia.
    """
    if tolerance <= 0:
        raise ValueError("tolerance positiva / positive tolerance / tolerancia positiva")
    baseline_summary = baseline.get("summary", {})
    reference = baseline_summary.get("best_verified") or baseline_summary.get("best_budget_feasible")
    if reference is None or not baseline.get("exact_enumeration"):
        raise ValueError("Baseline precisa ter exact_enumeration e best_verified/best_budget_feasible / Baseline needs exact_enumeration and best_verified/best_budget_feasible / La línea base necesita exact_enumeration y best_verified/best_budget_feasible")
    candidate_summary = candidate.get("summary", candidate)
    chosen = candidate_summary.get("best_verified") or candidate_summary.get("best_budget_feasible") or candidate_summary.get("best_by_energy")
    candidate_instance = candidate.get("identity", {}).get("instance_name", candidate_summary.get("instance"))
    baseline_instance = baseline.get("identity", {}).get("instance_name", baseline.get("instance"))
    if candidate_instance and baseline_instance and candidate_instance != baseline_instance:
        raise ValueError(f"Instâncias diferentes / Different instances / Instancias diferentes: {candidate_instance} != {baseline_instance}")
    candidate_parameters = candidate.get("identity", {}).get("parameters")
    baseline_parameters = baseline.get("identity", {}).get("parameters")
    if candidate_parameters and baseline_parameters:
        left = json.dumps(candidate_parameters, sort_keys=True)
        right = json.dumps(baseline_parameters, sort_keys=True)
        if left != right:
            raise ValueError("Pesos/Δ diferentes; o gap não é comparável / Different weights/Δ; gap is not comparable / Pesos/Δ diferentes; gap no comparable")
    if chosen is None:
        return {"reference_optimal": False, "reason": "Candidato sem solução / Candidate has no solution / Candidato sin solución"}
    f_gap = float(chosen["objective_without_budget"] - reference["objective_without_budget"])
    h_gap = float(chosen["energy_hamiltonian"] - reference["energy_hamiltonian"])
    scale_f = max(1.0, abs(float(reference["objective_without_budget"])))
    scale_h = max(1.0, abs(float(reference["energy_hamiltonian"])))
    return {
        "baseline_instance": baseline_instance, "candidate_instance": candidate_instance,
        "baseline_cells": reference["cells"], "candidate_cells": chosen["cells"],
        "same_cells": chosen["cells"] == reference["cells"],
        "baseline_objective": reference["objective_without_budget"],
        "candidate_objective": chosen["objective_without_budget"],
        "objective_gap_absolute": f_gap,
        "objective_gap_relative": f_gap / max(abs(float(reference["objective_without_budget"])), 1e-15),
        "baseline_energy": reference["energy_hamiltonian"],
        "candidate_energy": chosen["energy_hamiltonian"],
        "energy_gap_absolute": h_gap,
        "objective_matches_reference": abs(f_gap) <= tolerance * scale_f,
        "energy_matches_reference": abs(h_gap) <= tolerance * scale_h,
        "candidate_used_best_verified": candidate_summary.get("best_verified") is not None,
        "candidate_used_best_feasible": candidate_summary.get("best_budget_feasible") is not None,
        "candidate_slack_repaired": bool(chosen.get("provenance", {}).get("source") == "deterministic_slack_repair"),
        "baseline_enumerated_selections": baseline["enumerated_selections"],
        "comparison_note": "Células diferentes podem ter o mesmo objetivo em caso de ótimos degenerados. / Different cells may have equal objective under degenerate optima. / Celdas diferentes pueden tener igual objetivo en óptimos degenerados.",
    }


def model_from_result(inst: Instance, payload: dict) -> QUBOModel:
    """PT: reconstrói exatamente os pesos gravados na unidade do resultado.
    EN: rebuild exactly the weights recorded in the result unit.
    ES: reconstruye exactamente los pesos guardados en la unidad de resultado."""
    identity = payload.get("identity", {})
    parameters = identity.get("parameters")
    formulation = identity.get("formulation", "hard_targets_cost_connectivity" if not parameters else "soft_habitat_legacy")
    if formulation == "hard_targets_cost_connectivity" or (parameters and "area_delta" in parameters):
        from .hard_targets import build_hard_target_qubo
        return build_hard_target_qubo(inst, **(parameters or {}))
    return build_qubo(inst, **parameters) if parameters else build_qubo(inst)
