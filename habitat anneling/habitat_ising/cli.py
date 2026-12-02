"""Interface de terminal / Command-line interface / Interfaz de terminal."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .runner import VERSION, run_experiment


def _csv(value: str) -> list[str]:
    """PT: aceita ``small,medium``; EN: accepts ``small,medium``;
    ES: acepta ``small,medium``."""
    values = [part.strip() for part in value.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Lista vazia / Empty list / Lista vacía")
    return values


def build_parser() -> argparse.ArgumentParser:
    """PT: ajuda trilíngue curta; o README contém os detalhes científicos.
    EN: short trilingual help; README contains scientific details.
    ES: ayuda trilingüe breve; README contiene los detalles científicos."""
    parser = argparse.ArgumentParser(
        prog="habitat-ising",
        description="QUBO–Ising para proteção de habitats / for habitat protection / para protección de hábitats",
    )
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("--instance", type=_csv, default=["small"], help="small/facil, medium/medio, large/dificil, all ou caminho / or path / o ruta")
    parser.add_argument("--solver", type=_csv, default=["sa"], help="sa, tabu, local, cpsat, qa/qpu, hybrid/hibrido, classical_all ou all")
    parser.add_argument("--formulation", default="hard_targets", help="hard_targets (padrão/default) ou soft_habitat_legacy")
    parser.add_argument("--delta", type=float, default=50.0, help="Passo de custo/orçamento / cost-budget step / paso de costo-presupuesto")
    parser.add_argument("--area-delta", type=float, default=0.01, help="Passo conservador de área em ha / conservative area step in ha / paso conservador de área en ha")
    parser.add_argument("--lambda", dest="lambda_", type=float, default=0.5, help="Peso da conectividade / connectivity weight / peso de conectividad")
    parser.add_argument("--alpha", type=float, nargs="+", default=None, help="Somente modo legado / legacy mode only / solo modo legado")
    parser.add_argument("--pb", type=float, default=None, help="Penalidade de orçamento / budget penalty / penalización de presupuesto")
    parser.add_argument("--habitat-penalty", type=float, default=None, help="Penalidade P_H das metas duras / hard-target penalty / penalización de metas duras")
    parser.add_argument("--cost-weight", type=float, default=1.0, help="Peso eta do custo / cost weight / peso del costo")
    parser.add_argument("--cost-scale", type=float, default=None, help="Escala C do custo; padrão=soma dos custos / default=cost sum / defecto=suma de costos")
    parser.add_argument("--enforce-budget", action="store_true", help="Ativa o orçamento antigo como restrição dura / enforce legacy budget cap / activa el presupuesto antiguo")
    parser.add_argument("--constraint-encoding", default="linear_slack", help="linear_slack (padrão/default) ou squared_slack / linear_slack (default) or squared_slack / linear_slack (defecto) o squared_slack")
    parser.add_argument("--beta-e", type=float, default=None, help="Sobrepõe beta_E / override / sobrescribe")
    parser.add_argument("--beta-a", type=float, default=None, help="Sobrepõe beta_A / override / sobrescribe")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Sementes / seeds / semillas")
    parser.add_argument("--num-reads", "--leituras", type=int, default=1000, help="Leituras SA/tabu/local/QPU; CP-SAT e híbrido ignoram / CP-SAT and hybrid ignore / CP-SAT e híbrido ignoran")
    parser.add_argument("--batch-size", type=int, default=None, help="Leituras por lote / reads per batch / lecturas por lote")
    parser.add_argument("--sweeps", "--varreduras", type=int, default=500, help="Varreduras SA, iterações tabu ou flips máximos locais / SA sweeps, tabu iterations or local flip cap / barridos SA, iteraciones tabú o límite de flips")
    parser.add_argument("--tabu-tenure", type=int, default=10, help="Permanência tabu / tabu tenure / permanencia tabú")
    parser.add_argument("--cpsat-time-limit", type=float, default=60.0, help="Limite CP-SAT em s / CP-SAT limit in s / límite CP-SAT en s")
    parser.add_argument("--cpsat-workers", type=int, default=1, help="Workers CP-SAT; 1 favorece reprodutibilidade / 1 favors reproducibility / 1 favorece reproducibilidad")
    parser.add_argument("--cpsat-objective-scale", type=int, default=1_000_000_000_000, help="Escala inteira do objetivo CP-SAT / CP-SAT integer objective scale / escala entera del objetivo CP-SAT")
    parser.add_argument("--output", type=Path, default=None, help="Pasta de resultados / output folder / carpeta de resultados")
    parser.add_argument("--data-dir", type=Path, default=None, help="Pasta de dados opcional / optional data folder / carpeta de datos opcional")
    parser.add_argument("--seco", "--dry-run", action="store_true", help="Só planeja e estima; zero submissões / plan only, zero submissions / solo plan, cero envíos")
    parser.add_argument("--no-resume", action="store_true", help="Não retomar / do not resume / no reanudar")
    parser.add_argument("--no-ocean-sa", action="store_true", help="Força SA local / force local SA / fuerza SA local")
    parser.add_argument("--embedding-timeout", type=int, default=180, help="Segundos / seconds / segundos")
    parser.add_argument("--embedding-threads", type=int, default=4, help="Threads do minorminer / minorminer threads / hilos de minorminer")
    parser.add_argument("--chain-strength", type=float, default=None, help="Opcional; padrão do Ocean se omitido / Ocean default if omitted / valor Ocean si se omite")
    parser.add_argument("--annealing-time-us", type=float, default=20.0, help="Tempo de recozimento QPU / QPU annealing time / tiempo de recocido QPU")
    parser.add_argument("--hybrid-time-limit", type=float, default=None, help="Limite opcional do híbrido em s / optional hybrid limit in s / límite híbrido opcional en s")
    parser.add_argument("--strict-errors", action="store_true", help="Interrompe no primeiro erro / stop on first error / detener en el primer error")
    parser.add_argument("--quiet", action="store_true", help="Menos mensagens / fewer messages / menos mensajes")
    return parser


def main(argv=None) -> int:
    """PT/EN/ES: ponto de entrada / entry point / punto de entrada."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run_experiment(
            instance=args.instance, solver=args.solver, formulation=args.formulation,
            delta=args.delta, area_delta=args.area_delta,
            lambda_=args.lambda_, alpha=args.alpha, pb=args.pb,
            beta_e=args.beta_e, beta_a=args.beta_a, habitat_penalty=args.habitat_penalty,
            cost_weight=args.cost_weight, cost_scale=args.cost_scale,
            enforce_budget=args.enforce_budget, constraint_encoding=args.constraint_encoding,
            seeds=args.seeds,
            num_reads=args.num_reads, batch_size=args.batch_size, sweeps=args.sweeps,
            tabu_tenure=args.tabu_tenure, cpsat_time_limit=args.cpsat_time_limit,
            cpsat_workers=args.cpsat_workers, cpsat_objective_scale=args.cpsat_objective_scale,
            output_dir=args.output, data_dir=args.data_dir, dry_run=args.seco,
            prefer_ocean=not args.no_ocean_sa, embedding_timeout=args.embedding_timeout,
            embedding_threads=args.embedding_threads, chain_strength=args.chain_strength,
            annealing_time_us=args.annealing_time_us, hybrid_time_limit=args.hybrid_time_limit,
            resume=not args.no_resume, continue_on_error=not args.strict_errors,
            verbose=not args.quiet,
        )
        if args.seco and args.quiet:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2 if result.get("failed", 0) else 0
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"ERRO/ERROR/ERROR: {exc}\n")
    except KeyboardInterrupt:
        print("\nInterrompido; lotes concluídos foram preservados. / Interrupted; completed batches preserved. / Interrumpido; lotes completados preservados.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
