#!/usr/bin/env python3
"""Estima toda a cota QPU / Estimate all QPU quota / Estima toda la cuota QPU.

PT: cobre as três instâncias por padrão, sem cliente, embedding ou submissão.
EN: covers all three instances by default, with no client, embedding or submission.
ES: cubre las tres instancias por defecto, sin cliente, embedding ni envío.

Exemplo / Example / Ejemplo:
    python examples/estimate_qpu.py --num-reads 1000 --seeds 42 43 44
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from habitat_ising import run_experiment


def _csv(value):
    """PT/EN/ES: lista separada por vírgulas / comma-separated list / lista por comas."""
    return [v.strip() for v in value.split(",") if v.strip()]


def estimate_all_qpu(instance="all", seeds=(42,), num_reads=1000, batch_size=500,
                     delta=50.0, lambda_=0.5, alpha=None, pb=None,
                     annealing_time_us=20.0, output=None, existing_results=None,
                     formulation="hard_targets", area_delta=0.01,
                     cost_weight=1.0, cost_scale=None, habitat_penalty=None,
                     enforce_budget=False, constraint_encoding="linear_slack",
                     beta_e=None, beta_a=None):
    """PT: função de notebook; retorna o plano e opcionalmente grava JSON.
    EN: notebook function; return the plan and optionally write JSON.
    ES: función de notebook; devuelve el plan y opcionalmente escribe JSON."""
    plan = run_experiment(
        instance=instance, solver="qpu", seeds=seeds, num_reads=num_reads,
        batch_size=batch_size, formulation=formulation, area_delta=area_delta,
        cost_weight=cost_weight, cost_scale=cost_scale, habitat_penalty=habitat_penalty,
        enforce_budget=enforce_budget, constraint_encoding=constraint_encoding,
        beta_e=beta_e, beta_a=beta_a,
        delta=delta, lambda_=lambda_, alpha=alpha, pb=pb,
        annealing_time_us=annealing_time_us, output_dir=existing_results,
        seco=True, resume=existing_results is not None, verbose=False,
    )
    plan["qpu_access_performed"] = False
    plan["embedding_search_performed"] = False
    plan["scope"] = "QPU somente; híbrido possui contabilização própria / QPU only; hybrid has separate accounting / Solo QPU; híbrido tiene contabilidad propia"
    for unit in plan["units"]:
        if not unit["already_completed"]:
            resources = unit["model_summary"]
            print(f"{unit['instance']:<6} seed={unit['seed']:<4} lógicos/logical/lógicos={resources['logical_variables']:<3} "
                  f"acoplamentos/couplers/acopladores={resources['nonzero_couplers']:<5} "
                  f"codificação/encoding/codificación={resources.get('constraint_encoding', 'n/a'):<13} "
                  f"QPU≈{unit['estimated_qpu_ms_with_margin'] / 1000:.4f} s")
    print(f"TOTAL PENDENTE / PENDING TOTAL / TOTAL PENDIENTE: "
          f"{plan['estimated_pending_qpu_ms_with_25pct_margin'] / 1000:.4f} s (margem/margin/margen 25%)")
    print(plan["estimate_note"])
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
        print(f"JSON: {path.resolve()}")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=_csv, default=["all"], help="all ou small,medium,large / or / o")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--num-reads", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--formulation", default="hard_targets", help="hard_targets ou soft_habitat_legacy")
    parser.add_argument("--delta", type=float, default=50.0)
    parser.add_argument("--area-delta", type=float, default=0.01)
    parser.add_argument("--cost-weight", type=float, default=1.0)
    parser.add_argument("--cost-scale", type=float, default=None)
    parser.add_argument("--habitat-penalty", type=float, default=None)
    parser.add_argument("--enforce-budget", action="store_true")
    parser.add_argument("--constraint-encoding", default="linear_slack", help="linear_slack ou squared_slack / linear_slack or squared_slack / linear_slack o squared_slack")
    parser.add_argument("--beta-e", type=float, default=None)
    parser.add_argument("--beta-a", type=float, default=None)
    parser.add_argument("--lambda", dest="lambda_", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, nargs="+", default=None)
    parser.add_argument("--pb", type=float, default=None)
    parser.add_argument("--annealing-time-us", type=float, default=20.0)
    parser.add_argument("--output", type=Path, default=None, help="Salva estimativa JSON / save JSON estimate / guarda estimación JSON")
    parser.add_argument("--existing-results", type=Path, default=None, help="Desconta unidades concluídas / subtract completed units / descuenta unidades completadas")
    args = parser.parse_args()
    try:
        estimate_all_qpu(
            args.instance, args.seeds, args.num_reads, args.batch_size,
            args.delta, args.lambda_, args.alpha, args.pb,
            args.annealing_time_us, args.output, args.existing_results,
            formulation=args.formulation, area_delta=args.area_delta,
            cost_weight=args.cost_weight, cost_scale=args.cost_scale,
            habitat_penalty=args.habitat_penalty, enforce_budget=args.enforce_budget,
            constraint_encoding=args.constraint_encoding,
            beta_e=args.beta_e, beta_a=args.beta_a,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"ERRO/ERROR/ERROR: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
