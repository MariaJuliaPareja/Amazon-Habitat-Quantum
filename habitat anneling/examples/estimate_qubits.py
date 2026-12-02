#!/usr/bin/env python3
"""Estima qubits lógicos e físicos / Estimate logical and physical qubits /
Estima qubits lógicos y físicos.

PT: não submete amostras. Por padrão, imprime somente recursos lógicos exatos.
Com ``--target qpu``, consulta a topologia configurada e executa o ``minorminer``
para reportar o número físico real do embedding encontrado. Com ``--target pegasus16``
ou ``zephyr15``, usa uma topologia representativa offline, sem credenciais. A busca
pode demorar, mas não consome cota de amostragem.
EN: no samples are submitted. By default, print exact logical resources only.
With ``--target qpu``, query the configured topology and run minorminer to report
the actual physical qubits of the found embedding. Search may take time, but no
sampling quota is consumed.
ES: no envía muestras. Por defecto imprime solo recursos lógicos exactos. Con
``--target qpu``, consulta la topología configurada y ejecuta minorminer para
reportar los qubits físicos reales del embedding encontrado.

Exemplos / Examples / Ejemplos:
    python examples/estimate_qubits.py --instance all
    python examples/estimate_qubits.py --instance all --compare-encodings
    python examples/estimate_qubits.py --instance all --compare-encodings --target pegasus16
    python examples/estimate_qubits.py --instance small --target qpu --embedding-timeout 300
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from habitat_ising import (
    __version__, embedding_qubit_report, load_instance, logical_qubit_report,
)
from habitat_ising.data import INSTANCE_ALIASES, normalize_text
from habitat_ising.hard_targets import build_hard_target_qubo


def _csv(value: str) -> list[str]:
    """PT/EN/ES: lista separada por vírgulas / comma-separated list / lista por comas."""
    values = [part.strip() for part in value.split(",") if part.strip()]
    if not values:
        raise ValueError("Lista vazia / Empty list / Lista vacía")
    return values


def _model(instance: str, args, encoding: str):
    inst = load_instance(instance)
    return inst, build_hard_target_qubo(
        inst, delta=args.delta, area_delta=args.area_delta, lambda_=args.lambda_,
        cost_weight=args.cost_weight, cost_scale=args.cost_scale,
        ph=args.habitat_penalty, enforce_budget=args.enforce_budget,
        constraint_encoding=encoding, beta_e=args.beta_e, beta_a=args.beta_a,
    )


def _offline_target_graph(name: str):
    """PT/EN/ES: topologia representativa para estimativa sem credenciais."""
    try:
        import dwave_networkx as dnx
    except ImportError as exc:
        raise RuntimeError(
            "Instale / Install / Instale: python -m pip install dwave-networkx"
        ) from exc
    if name == "pegasus16":
        return dnx.pegasus_graph(16)
    if name == "zephyr15":
        return dnx.zephyr_graph(15)
    raise ValueError(f"Topologia offline desconhecida / Unknown offline topology / Topología offline desconocida: {name}")


def build_reports(args) -> list[dict]:
    """PT/EN/ES: monta relatórios por instância e codificação."""
    encodings = ["linear_slack", "squared_slack"] if args.compare_encodings else [args.constraint_encoding]
    qpu = None
    target_graph = None
    if args.target == "qpu":
        try:
            from dwave.system import DWaveSampler
        except ImportError as exc:
            raise RuntimeError(
                "Instale / Install / Instale: python -m pip install -r requirements.txt"
            ) from exc
        qpu = DWaveSampler()
    elif args.target != "none":
        target_graph = _offline_target_graph(args.target)
    reports = []
    instances = []
    for requested in args.instance:
        key = normalize_text(requested)
        names = ["small", "medium", "large"] if key in {"all", "todos", "todas"} else [INSTANCE_ALIASES.get(key, requested)]
        for name in names:
            if name not in instances:
                instances.append(name)
    for instance in instances:
        for encoding in encodings:
            inst, model = _model(instance, args, encoding)
            report = logical_qubit_report(model)
            if args.target != "none":
                report = embedding_qubit_report(
                    model, qpu=qpu, target_graph=target_graph, cache_dir=args.cache, seed=args.seed,
                    timeout=args.embedding_timeout, threads=args.embedding_threads,
                )
            report.update({
                "version": __version__, "instance": inst.tier,
                "instance_name": inst.name, "target": args.target,
            })
            reports.append(report)
    return reports


def _format_row(report: dict) -> str:
    physical = report.get("physical_qubits")
    physical_text = "—" if physical is None else str(physical)
    chain = report.get("mean_chain_length")
    chain_text = "—" if chain is None else f"{chain:.2f}"
    return (
        f"{report['instance']:<6} {report.get('constraint_encoding', 'n/a'):<13} "
        f"lógicos/logical={report['logical_qubits']:<4} "
        f"acoplamentos/couplers={report['logical_couplers']:<6} "
        f"físicos/physical={physical_text:<6} cadeia/chain={chain_text:<6} "
        f"status={report['physical_qubits_status']}"
    )


def main() -> int:
    """PT/EN/ES: interface de terminal / command-line interface / interfaz de terminal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=_csv, default=["all"], help="all ou small,medium,large / or / o")
    parser.add_argument("--target", choices=["none", "qpu", "pegasus16", "zephyr15"], default="none", help="none=só lógicos / logical only / solo lógicos; qpu=topologia real / real topology / topología real; pegasus16/zephyr15=representativo / representative / representativo")
    parser.add_argument("--compare-encodings", action="store_true", help="Compara linear_slack com squared_slack / compare / compara")
    parser.add_argument("--constraint-encoding", default="linear_slack", help="linear_slack ou squared_slack / linear_slack or squared_slack / linear_slack o squared_slack")
    parser.add_argument("--delta", type=float, default=50.0)
    parser.add_argument("--area-delta", type=float, default=0.01)
    parser.add_argument("--lambda", dest="lambda_", type=float, default=0.5)
    parser.add_argument("--cost-weight", type=float, default=1.0)
    parser.add_argument("--cost-scale", type=float, default=None)
    parser.add_argument("--habitat-penalty", type=float, default=None)
    parser.add_argument("--enforce-budget", action="store_true")
    parser.add_argument("--beta-e", type=float, default=None)
    parser.add_argument("--beta-a", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embedding-timeout", type=int, default=180)
    parser.add_argument("--embedding-threads", type=int, default=4)
    parser.add_argument("--cache", type=Path, default=Path("results/embedding_cache"), help="Cache por topologia / topology cache / caché por topología")
    parser.add_argument("--output", type=Path, default=None, help="Salva relatório JSON / save JSON report / guarda informe JSON")
    args = parser.parse_args()
    try:
        reports = build_reports(args)
        for report in reports:
            print(_format_row(report))
        print("Nenhuma amostra QPU foi submetida / No QPU sample was submitted / No se envió ninguna muestra QPU.")
        if args.output:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(json.dumps({"version": __version__, "sampling_submitted": False, "reports": reports}, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            temporary.replace(path)
            print(f"JSON: {path.resolve()}")
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(2, f"ERRO/ERROR/ERROR: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
