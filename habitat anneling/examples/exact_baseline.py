#!/usr/bin/env python3
"""Baseline exato por enumeração / Exact baseline by enumeration /
Línea base exacta por enumeración.

PT: para cada x, determina analiticamente as folgas exatas, sem enumerá-las.
Na formulação corrigida, só seleções com as quatro metas originais e igualdades
quantizadas podem ser o melhor plano verificado; o orçamento só é exigido quando
ativado. EN: determine exact slacks analytically for each x and verify all active
constraints. ES: determina holguras exactas analíticamente y verifica todas las
restricciones activas.
"""

import argparse
import json
import sys
import time
from pathlib import Path

# PT/EN/ES: torna a raiz do pacote visível / make package root visible /
# hace visible la raíz del paquete na execução direta.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from habitat_ising import build_hard_target_qubo, build_qubo, evaluate_sample, load_instance, repaired_slack_sample


def solve(inst, model):
    """PT/EN/ES: retorna melhor energia e melhor objetivo entre factíveis."""
    best_energy = None
    best_feasible = None
    best_verified = None
    start = time.perf_counter()
    for state in range(1 << inst.n):
        x = [(state >> i) & 1 for i in range(inst.n)]
        if getattr(model, "formulation_mode", "soft") == "hard_targets_cost_connectivity":
            raw = dict(zip(model.names, x + [0] * model.m))
            repair = repaired_slack_sample(model, raw)
            sample = repair["sample"] if repair else raw
        else:
            used = sum(w * bit for w, bit in zip(model.weights, x))
            max_slack = (1 << model.m) - 1
            slack = min(max(0, model.integer_budget - used), max_slack)
            y = [(slack >> k) & 1 for k in range(model.m)]
            sample = dict(zip(model.names, x + y))
        record = evaluate_sample(inst, model, sample)
        if best_energy is None or record["energy_hamiltonian"] < best_energy["energy_hamiltonian"]:
            best_energy = record
        if record["budget_feasible"] and (
            best_feasible is None or record["objective_without_budget"] < best_feasible["objective_without_budget"]
        ):
            best_feasible = record
        budget_verified = True
        if record.get("budget_enforced", True):
            budget_verified = record["budget_feasible"] and record["quantized_exact"]
        targets_verified = record.get("all_habitat_targets_met", True) and record.get("quantized_habitats_exact", True)
        if budget_verified and targets_verified and (
            best_verified is None or record["objective_without_budget"] < best_verified["objective_without_budget"]
        ):
            best_verified = record
    return {
        "instance": inst.name, "enumerated_selections": 1 << inst.n,
        "seconds": time.perf_counter() - start,
        "best_energy": best_energy, "best_budget_feasible": best_feasible,
        "best_verified": best_verified,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", choices=["small", "medium"], default="small")
    parser.add_argument("--formulation", default="hard_targets", choices=["hard_targets", "soft_habitat_legacy"])
    parser.add_argument("--delta", type=float, default=50.0)
    parser.add_argument("--area-delta", type=float, default=0.01)
    parser.add_argument("--lambda", dest="lambda_", type=float, default=0.5)
    parser.add_argument("--pb", type=float, default=None)
    parser.add_argument("--enforce-budget", action="store_true")
    args = parser.parse_args()
    inst = load_instance(args.instance)
    if args.formulation == "hard_targets":
        model = build_hard_target_qubo(
            inst, delta=args.delta, area_delta=args.area_delta, lambda_=args.lambda_,
            pb=args.pb, enforce_budget=args.enforce_budget,
        )
    else:
        model = build_qubo(inst, delta=args.delta, lambda_=args.lambda_, pb=args.pb)
    result = solve(inst, model)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
