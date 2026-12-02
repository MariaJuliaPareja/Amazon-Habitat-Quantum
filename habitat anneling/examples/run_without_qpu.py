#!/usr/bin/env python3
"""Roda somente sem QPU / Run only without QPU / Ejecuta solamente sin QPU.

PT: usa SA, busca tabu, descida local e/ou CP-SAT; nunca chama QPU nem Leap híbrido.
EN: use SA, tabu search, local descent and/or CP-SAT; never call QPU or Leap.
ES: usa SA, búsqueda tabú, descenso local y/o CP-SAT; nunca llama a QPU ni Leap.

Exemplo / Example / Ejemplo:
    python examples/run_without_qpu.py --instance all --num-reads 1000 --plot
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from habitat_ising import run_experiment


def _csv(value):
    return [v.strip() for v in value.split(",") if v.strip()]


def run_without_qpu(instance="all", seeds=(42,), num_reads=1000, sweeps=500,
                    delta=50.0, lambda_=0.5, alpha=None, pb=None,
                    output="results/sem_qpu", prefer_ocean=True, plot=False,
                    solvers="classical_all", tabu_tenure=10,
                    cpsat_time_limit=60.0, cpsat_workers=1,
                    cpsat_objective_scale=1_000_000_000_000,
                    formulation="hard_targets", area_delta=0.01,
                    cost_weight=1.0, cost_scale=None, habitat_penalty=None,
                    enforce_budget=False, constraint_encoding="linear_slack",
                    beta_e=None, beta_a=None):
    """PT: função de notebook com os mesmos pesos da formulação central.
    EN: notebook function using the same weights as the central formulation.
    ES: función de notebook con los mismos pesos de la formulación central."""
    result = run_experiment(
        instance=instance, solver=solvers, seeds=seeds, num_reads=num_reads,
        formulation=formulation, area_delta=area_delta, cost_weight=cost_weight,
        cost_scale=cost_scale, habitat_penalty=habitat_penalty,
        enforce_budget=enforce_budget, constraint_encoding=constraint_encoding,
        beta_e=beta_e, beta_a=beta_a,
        sweeps=sweeps, tabu_tenure=tabu_tenure,
        cpsat_time_limit=cpsat_time_limit, cpsat_workers=cpsat_workers,
        cpsat_objective_scale=cpsat_objective_scale,
        delta=delta, lambda_=lambda_, alpha=alpha, pb=pb,
        output_dir=output, prefer_ocean=prefer_ocean, verbose=True,
    )
    for unit in result["results"]:
        if unit.get("status") != "completed":
            continue
        summary = unit["summary"]
        best = summary["best_verified"] or summary["best_budget_feasible"]
        print(f"{unit['identity']['instance']} | {unit['identity']['solver']}: "
              f"verificadas/verified/verificadas={summary['verified_candidates']}/{summary['reads']} "
              f"(reparos/repairs/reparos={summary['slack_repaired_reads']}); "
              f"células/cells/celdas={best['cells'] if best else None}")
        if unit["identity"]["solver"] == "cpsat":
            certificate = summary["batch_metadata"][0]
            print(f"  CP-SAT: status={certificate['status']}; "
                  f"gap={certificate['objective_gap_relative']:.6g}; "
                  f"ótimo provado/proven optimal/óptimo probado={certificate['optimality_proven']}")
        if plot:
            # PT: cada mapa usa o JSON completo da unidade e todos os pesos originais.
            # EN: each map uses the complete unit JSON and all original weights.
            # ES: cada mapa usa el JSON completo de la unidad y todos los pesos originales.
            from examples.plot_maps import plot_maps
            unit_file = Path(result["output_dir"]) / "runs" / f"{unit['key']}.json"
            map_file = Path(result["output_dir"]) / "maps" / f"{unit['key']}.png"
            plotted = plot_maps(unit["identity"]["instance"], result=unit_file, output=map_file)
            print(f"  mapa/map/mapa: {plotted['output']}; restrições duras/hard constraints/restricciones duras="
                  f"{plotted['all_hard_constraints_satisfied']}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=_csv, default=["all"], help="all ou small,medium,large")
    parser.add_argument("--formulation", default="hard_targets", help="hard_targets ou soft_habitat_legacy")
    parser.add_argument("--solvers", type=_csv, default=["classical_all"], help="classical_all ou sa,tabu,local,cpsat")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--num-reads", type=int, default=1000)
    parser.add_argument("--sweeps", type=int, default=500)
    parser.add_argument("--tabu-tenure", type=int, default=10)
    parser.add_argument("--cpsat-time-limit", type=float, default=60.0)
    parser.add_argument("--cpsat-workers", type=int, default=1)
    parser.add_argument("--cpsat-objective-scale", type=int, default=1_000_000_000_000)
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
    parser.add_argument("--output", type=Path, default=Path("results/sem_qpu"))
    parser.add_argument("--no-ocean-sa", action="store_true", help="Força SA Python local / force local Python SA / fuerza SA Python local")
    parser.add_argument("--plot", action="store_true", help="Gera PNG+auditoria; requer matplotlib / requires matplotlib / requiere matplotlib")
    args = parser.parse_args()
    try:
        result = run_without_qpu(args.instance, args.seeds, args.num_reads, args.sweeps,
                                 args.delta, args.lambda_, args.alpha, args.pb,
                                 args.output, not args.no_ocean_sa, args.plot,
                                 args.solvers, args.tabu_tenure, args.cpsat_time_limit,
                                 args.cpsat_workers, args.cpsat_objective_scale,
                                 args.formulation, args.area_delta, args.cost_weight,
                                 args.cost_scale, args.habitat_penalty, args.enforce_budget,
                                 args.constraint_encoding, args.beta_e, args.beta_a)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(2, f"ERRO/ERROR/ERROR: {exc}\n")
    return 2 if result.get("failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
