#!/usr/bin/env python3
"""Roda somente QPU / Run QPU only / Ejecuta solamente QPU.

PT: sem --confirmar-qpu, apenas estima e encerra. Com a confirmação, executa
somente quantum annealing; nunca substitui por SA ou híbrido.
EN: without --confirmar-qpu, only estimate and exit. With confirmation, run only
quantum annealing; never substitute SA or hybrid.
ES: sin --confirmar-qpu, solo estima y termina. Con confirmación, ejecuta solo
quantum annealing; nunca sustituye por SA ni híbrido.

Exemplos / Examples / Ejemplos:
    python examples/run_qpu_only.py --instance facil --num-reads 1000
    python examples/run_qpu_only.py --instance facil --num-reads 1000 --confirmar-qpu
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from habitat_ising import run_experiment


def _csv(value):
    return [v.strip() for v in value.split(",") if v.strip()]


def run_qpu_only(instance="small", seeds=(42,), num_reads=1000, batch_size=500,
                 delta=50.0, lambda_=0.5, alpha=None, pb=None,
                 annealing_time_us=20.0, embedding_timeout=180,
                 chain_strength=None, output="results/somente_qpu",
                 confirm_qpu=False, plot=False, formulation="hard_targets",
                 area_delta=0.01, cost_weight=1.0, cost_scale=None,
                 habitat_penalty=None, enforce_budget=False,
                 constraint_encoding="linear_slack", beta_e=None, beta_a=None):
    """PT: validação e dry-run ocorrem dentro da função, inclusive no notebook.
    EN: validation and dry-run happen inside the function, including notebooks.
    ES: validación y modo seco ocurren dentro de la función, incluso en notebook."""
    result = run_experiment(
        instance=instance, solver="qpu", seeds=seeds, num_reads=num_reads,
        batch_size=batch_size, formulation=formulation, area_delta=area_delta,
        cost_weight=cost_weight, cost_scale=cost_scale, habitat_penalty=habitat_penalty,
        enforce_budget=enforce_budget, constraint_encoding=constraint_encoding,
        beta_e=beta_e, beta_a=beta_a,
        delta=delta, lambda_=lambda_, alpha=alpha, pb=pb,
        annealing_time_us=annealing_time_us, embedding_timeout=embedding_timeout,
        chain_strength=chain_strength, output_dir=output,
        seco=not confirm_qpu, verbose=True,
    )
    if not confirm_qpu:
        print("Nada submetido. Revise a estimativa e repita com --confirmar-qpu. / "
              "Nothing submitted. Review estimate and repeat with --confirmar-qpu. / "
              "Nada enviado. Revise la estimación y repita con --confirmar-qpu.")
        return result
    for unit in result["results"]:
        if unit.get("status") != "completed":
            continue
        summary = unit["summary"]
        best = summary["best_verified"] or summary["best_budget_feasible"]
        print(f"{unit['identity']['instance']}: QPU={summary['qpu_access_us_total'] / 1e6:.6f} s; "
              f"verificadas/verified/verificadas={summary['verified_candidates']}/{summary['reads']} "
              f"(reparos/repairs/reparos={summary['slack_repaired_reads']}); "
              f"células/cells/celdas={best['cells'] if best else None}")
        if plot:
            from examples.plot_maps import plot_maps
            unit_file = Path(result["output_dir"]) / "runs" / f"{unit['key']}.json"
            map_file = Path(result["output_dir"]) / "maps" / f"{unit['key']}.png"
            plotted = plot_maps(unit["identity"]["instance"], result=unit_file, output=map_file)
            print(f"  mapa/map/mapa: {plotted['output']}; restrições duras/hard constraints/restricciones duras="
                  f"{plotted['all_hard_constraints_satisfied']}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=_csv, default=["small"], help="small, medium, large ou all")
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
    parser.add_argument("--embedding-timeout", type=int, default=180)
    parser.add_argument("--chain-strength", type=float, default=None)
    parser.add_argument("--output", type=Path, default=Path("results/somente_qpu"))
    parser.add_argument("--confirmar-qpu", "--confirm-qpu", action="store_true", help="Confirma consumo de cota / confirm quota use / confirma uso de cuota")
    parser.add_argument("--plot", action="store_true", help="Gera PNG+auditoria; requer matplotlib / requires matplotlib / requiere matplotlib")
    args = parser.parse_args()
    try:
        result = run_qpu_only(
            args.instance, args.seeds, args.num_reads, args.batch_size,
            args.delta, args.lambda_, args.alpha, args.pb,
            args.annealing_time_us, args.embedding_timeout,
            args.chain_strength, args.output, args.confirmar_qpu, args.plot,
            formulation=args.formulation, area_delta=args.area_delta,
            cost_weight=args.cost_weight, cost_scale=args.cost_scale,
            habitat_penalty=args.habitat_penalty, enforce_budget=args.enforce_budget,
            constraint_encoding=args.constraint_encoding,
            beta_e=args.beta_e, beta_a=args.beta_a,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(2, f"ERRO/ERROR/ERROR: {exc}\n")
    return 2 if result.get("failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
