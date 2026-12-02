"""Execução resumível / Resumible execution / Ejecución reanudable.

PT: cada semente é uma unidade; cada lote de QPU concluído é salvo antes do
seguinte. EN: each seed is a unit; every completed QPU batch is saved before
the next one. ES: cada semilla es una unidad; cada lote de QPU terminado se
guarda antes del siguiente.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Iterable, Sequence

from .data import INSTANCE_ALIASES, load_instance, normalize_text, project_root
from .formulation import Parameters, build_qubo, normalize_parameters, summarize_samples
from .hard_targets import build_hard_target_qubo
from .solvers import (
    SolverNoSolution, estimate_qpu_ms, normalize_solver, solve_cpsat,
    solve_hybrid, solve_local, solve_qpu_batch, solve_sa, solve_tabu,
)

VERSION = "2.2.0"


def normalize_formulation(value: str) -> str:
    """PT: formulação corrigida por padrão; legado somente explícito.

    EN: corrected formulation by default; legacy mode only when explicit.
    ES: formulación corregida por defecto; modo legado solo explícito.
    """
    key = normalize_text(value)
    aliases = {
        "hard_targets_cost_connectivity": "hard_targets_cost_connectivity",
        "soft_habitat_legacy": "soft_habitat_legacy",
        "hard": "hard_targets_cost_connectivity", "hard_targets": "hard_targets_cost_connectivity",
        "metas_duras": "hard_targets_cost_connectivity", "custo_conectividade": "hard_targets_cost_connectivity",
        "cost_connectivity": "hard_targets_cost_connectivity", "corrigido": "hard_targets_cost_connectivity",
        "corrigida": "hard_targets_cost_connectivity", "costo_conectividad": "hard_targets_cost_connectivity",
        "soft": "soft_habitat_legacy", "legacy": "soft_habitat_legacy", "legado": "soft_habitat_legacy",
        "metas_suaves": "soft_habitat_legacy", "soft_habitat": "soft_habitat_legacy",
    }
    if key not in aliases:
        raise ValueError("Formulação desconhecida / Unknown formulation / Formulación desconocida. Use hard_targets ou soft_habitat_legacy.")
    return aliases[key]


def _canonical_instances(instance) -> list[str]:
    """PT: aceita alias, lista ou ``all`` sem filtrar erros silenciosamente.
    EN: accept aliases, lists or ``all`` without silently filtering mistakes.
    ES: acepta alias, listas o ``all`` sin filtrar errores silenciosamente."""
    values = [instance] if isinstance(instance, (str, Path)) else list(instance)
    result = []
    for value in values:
        key = normalize_text(value)
        if key in {"all", "todos", "todas", "todas_as_instancias"}:
            names = ["small", "medium", "large"]
        elif isinstance(value, Path) or Path(str(value)).exists():
            names = [str(value)]
        else:
            names = [INSTANCE_ALIASES.get(key, key)]
        for name in names:
            if name not in result:
                result.append(name)
    if not result:
        raise ValueError("Nenhuma instância / No instance / Ninguna instancia")
    return result


def _canonical_solvers(solver) -> list[str]:
    """PT: ``all`` significa SA→tabu→local→CP-SAT→QPU→híbrido, ordem determinística.
    EN: ``all`` means SA→tabu→local→CP-SAT→QPU→hybrid, in deterministic order.
    ES: ``all`` significa SA→tabú→local→CP-SAT→QPU→híbrido, en orden determinista."""
    values = [solver] if isinstance(solver, str) else list(solver)
    result = []
    for value in values:
        key = normalize_text(value)
        if key in {"all", "todos", "todas"}:
            names = ["sa", "tabu", "local", "cpsat", "qpu", "hybrid"]
        elif key in {"classical_all", "todos_classicos", "todos_clasicos"}:
            names = ["sa", "tabu", "local", "cpsat"]
        else:
            names = [normalize_solver(str(value))]
        for name in names:
            if name not in result:
                result.append(name)
    if not result:
        raise ValueError("Nenhum solver / No solver / Ningún solver")
    return result


def _positive_int(value, name: str, allow_zero: bool = False) -> int:
    """PT/EN/ES: inteiro positivo / positive integer / entero positivo."""
    if isinstance(value, bool):
        raise ValueError(f"{name} inválido / invalid / inválido")
    try:
        converted = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} inválido / invalid / inválido") from exc
    if converted != float(value) or converted < (0 if allow_zero else 1):
        raise ValueError(f"{name} inválido / invalid / inválido")
    return converted


def _json_write(path: Path, payload: dict) -> None:
    """PT: escrita atômica evita arquivo final truncado após interrupção.
    EN: atomic writing avoids a truncated final file after interruption.
    ES: escritura atómica evita un archivo final truncado tras interrupción."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _jsonl_append(path: Path, payload: dict) -> None:
    """PT: append+flush+fsync torna o progresso visível imediatamente.
    EN: append+flush+fsync makes progress immediately visible.
    ES: append+flush+fsync hace el progreso inmediatamente visible."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _jsonl_read(path: Path) -> list[dict]:
    """PT: lê registros válidos e aponta linha truncada, sem apagá-la.
    EN: read valid records and flag truncated lines without deleting them.
    ES: lee registros válidos y señala líneas truncadas sin borrarlas."""
    if not path.exists():
        return []
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSONL truncado/corrompido / truncated/corrupt / truncado/corrupto: {path}:{number}") from exc
    return records


def _key(payload: dict) -> str:
    """PT: chave depende de tudo que altera a unidade científica.
    EN: key depends on everything that changes the scientific unit.
    ES: la clave depende de todo lo que cambia la unidad científica."""
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def _without_samples(summary: dict) -> dict:
    """PT: JSONL fica compacto; o JSON da unidade guarda todas as amostras.
    EN: JSONL stays compact; the unit JSON stores every sample.
    ES: JSONL queda compacto; el JSON de la unidad guarda todas las muestras."""
    return {k: v for k, v in summary.items() if k not in {"all_samples", "verified_sample_details"}}


def _completed_run(output: Path, key: str) -> dict | None:
    """PT: unidade só é completa com status e resumo persistidos.
    EN: a unit is complete only with persisted status and summary.
    ES: una unidad solo está completa con estado y resumen persistidos."""
    path = output / "runs" / f"{key}.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") == "completed" and "summary" in payload:
        return payload
    if payload.get("status") == "infeasible" and "certificate" in payload:
        return payload
    return None


def run_experiment(
    instance="small",
    solver="sa",
    *,
    formulation: str = "hard_targets_cost_connectivity",
    delta: float = 50.0,
    lambda_: float = 0.5,
    alpha: Sequence[float] | None = None,
    pb: float | None = None,
    beta_e: float | None = None,
    beta_a: float | None = None,
    area_delta: float = 0.01,
    cost_weight: float = 1.0,
    cost_scale: float | None = None,
    habitat_penalty: float | None = None,
    enforce_budget: bool = False,
    constraint_encoding: str = "linear_slack",
    seeds: Iterable[int] = (42,),
    num_reads: int = 1000,
    batch_size: int | None = None,
    sweeps: int = 500,
    tabu_tenure: int = 10,
    cpsat_time_limit: float = 60.0,
    cpsat_workers: int = 1,
    cpsat_objective_scale: int = 1_000_000_000_000,
    output_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    dry_run: bool = False,
    seco: bool | None = None,
    prefer_ocean: bool = True,
    embedding_timeout: int = 180,
    embedding_threads: int = 4,
    chain_strength: float | None = None,
    annealing_time_us: float | None = 20.0,
    hybrid_time_limit: float | None = None,
    resume: bool = True,
    continue_on_error: bool = True,
    verbose: bool = True,
) -> dict:
    """PT: monta e executa qualquer instância por terminal ou notebook.
    EN: build and run any instance from terminal or notebook.
    ES: construye y ejecuta cualquier instancia desde terminal o notebook.

    ``seco=True``/``dry_run=True``: nenhum sampler, embedding ou escrita de resultado.
    No sampler, embedding or result writing in dry-run. / Sin sampler, embedding
    ni escritura de resultados en modo seco.
    """
    if seco is not None:
        dry_run = bool(seco)
    num_reads = _positive_int(num_reads, "num_reads")
    sweeps = _positive_int(sweeps, "sweeps")
    tabu_tenure = _positive_int(tabu_tenure, "tabu_tenure")
    cpsat_workers = _positive_int(cpsat_workers, "cpsat_workers")
    cpsat_objective_scale = _positive_int(cpsat_objective_scale, "cpsat_objective_scale")
    if not math.isfinite(cpsat_time_limit) or cpsat_time_limit <= 0:
        raise ValueError("cpsat_time_limit inválido / invalid / inválido")
    embedding_timeout = _positive_int(embedding_timeout, "embedding_timeout")
    embedding_threads = _positive_int(embedding_threads, "embedding_threads")
    seeds = [_positive_int(s, "seed", allow_zero=True) for s in seeds]
    if not seeds:
        raise ValueError("seeds vazio / empty / vacío")
    instances = _canonical_instances(instance)
    solvers = _canonical_solvers(solver)
    formulation = normalize_formulation(formulation)
    if not isinstance(enforce_budget, bool):
        raise ValueError("enforce_budget deve ser booleano / must be boolean / debe ser booleano")
    if formulation == "hard_targets_cost_connectivity" and alpha is not None:
        raise ValueError("alpha pertence ao modo legado; na formulação corrigida as metas são duras / alpha belongs to legacy mode; targets are hard here / alpha pertenece al modo legado; las metas son duras")
    output = Path(output_dir).expanduser() if output_dir else project_root() / "results" / "experimento"
    # A validação abaixo ocorre na função pública, inclusive no notebook.
    # Validation happens in the public function, including notebook use.
    # La validación ocurre en la función pública, también en notebook.
    loaded = [(name, load_instance(name, data_dir)) for name in instances]
    models = {}
    for name, inst in loaded:
        if formulation == "hard_targets_cost_connectivity":
            models[name] = build_hard_target_qubo(
                inst, delta=delta, area_delta=area_delta, lambda_=lambda_,
                cost_weight=cost_weight, cost_scale=cost_scale, ph=habitat_penalty,
                pb=pb, beta_e=beta_e, beta_a=beta_a, enforce_budget=enforce_budget,
                constraint_encoding=constraint_encoding,
            )
        else:
            params = normalize_parameters(
                inst, Parameters(alpha=tuple(alpha) if alpha is not None else (0.25,) * inst.h),
                delta=delta, lambda_=lambda_, pb=pb, beta_e=beta_e, beta_a=beta_a,
            )
            models[name] = build_qubo(inst, params)
    if batch_size is None:
        batch_sizes = {
            "sa": min(1000, num_reads), "tabu": min(1000, num_reads),
            "local": min(1000, num_reads), "cpsat": 1,
            "qpu": min(500, num_reads), "hybrid": 1,
        }
    else:
        batch = _positive_int(batch_size, "batch_size")
        batch_sizes = {s: batch for s in solvers}
        batch_sizes["cpsat"] = 1
    if chain_strength is not None and (not math.isfinite(chain_strength) or chain_strength <= 0):
        raise ValueError("chain_strength inválido / invalid / inválido")
    if annealing_time_us is not None and (not math.isfinite(annealing_time_us) or annealing_time_us <= 0):
        raise ValueError("annealing_time_us inválido / invalid / inválido")
    if hybrid_time_limit is not None and (not math.isfinite(hybrid_time_limit) or hybrid_time_limit <= 0):
        raise ValueError("hybrid_time_limit inválido / invalid / inválido")

    units = []
    for name, inst in loaded:
        model = models[name]
        for solver_name in solvers:
            for seed in seeds:
                identity = {
                    "version": VERSION, "instance": name, "instance_name": inst.name,
                    "formulation": formulation,
                    "solver": solver_name, "seed": seed, "num_reads": num_reads,
                    "batch_size": batch_sizes[solver_name], "sweeps": sweeps,
                    "tabu_tenure": tabu_tenure if solver_name == "tabu" else None,
                    "cpsat_time_limit": cpsat_time_limit if solver_name == "cpsat" else None,
                    "cpsat_workers": cpsat_workers if solver_name == "cpsat" else None,
                    "cpsat_objective_scale": cpsat_objective_scale if solver_name == "cpsat" else None,
                    "parameters": model.params.to_dict(), "prefer_ocean": prefer_ocean,
                    "chain_strength": chain_strength, "annealing_time_us": annealing_time_us,
                    "hybrid_time_limit": hybrid_time_limit,
                }
                key = _key(identity)
                n_batches = 1 if solver_name in {"cpsat", "hybrid"} else math.ceil(num_reads / batch_sizes[solver_name])
                estimate_ms = estimate_qpu_ms(num_reads, batch_sizes[solver_name], annealing_time_us or 20.0) if solver_name == "qpu" else None
                units.append({
                    "key": key, "identity": identity, "instance": name, "solver": solver_name,
                    "seed": seed, "batches": n_batches, "estimated_qpu_ms_with_margin": estimate_ms,
                    "model_summary": model.summary(), "already_completed": bool(resume and _completed_run(output, key)),
                })
    plan = {
        "version": VERSION, "formulation": formulation, "dry_run": dry_run, "output_dir": str(output),
        "units": units, "total_units": len(units),
        "pending_units": sum(not unit["already_completed"] for unit in units),
        "estimated_pending_qpu_ms_with_25pct_margin": sum(
            unit["estimated_qpu_ms_with_margin"] or 0 for unit in units if not unit["already_completed"]
        ),
        "hybrid_quota_note": "Híbrido: cota não limitada pela estimativa de QPU; confira o Leap. / Hybrid: quota not bounded by QPU estimate; check Leap. / Híbrido: cuota no limitada por la estimación QPU; consulte Leap.",
        "estimate_note": "Estimativa QPU aproximada com margem de 25%; não é garantia de cobrança. / Approximate QPU estimate with 25% margin; not a billing guarantee. / Estimación QPU aproximada con 25% de margen; no garantiza facturación.",
    }
    if verbose:
        print(f"Plano / Plan / Plan: {len(units)} unidades / units / unidades; pendentes / pending / pendientes={plan['pending_units']}")
        for unit in units:
            status = "concluída/done/completada" if unit["already_completed"] else "pendente/pending/pendiente"
            print(f"  {unit['instance']} | {unit['solver']} | seed={unit['seed']} | {status} | key={unit['key']}")
        if plan["estimated_pending_qpu_ms_with_25pct_margin"]:
            print(f"QPU estimada / estimated / estimada: {plan['estimated_pending_qpu_ms_with_25pct_margin'] / 1000:.3f} s (+25%)")
        if dry_run:
            print("SECO/DRY/SECO: nenhum sampler criado, nenhum embedding, nenhuma submissão. / No sampler, embedding or submission. / Sin sampler, embedding ni envío.")
    if dry_run:
        return plan

    output.mkdir(parents=True, exist_ok=True)
    results_path = output / "results.jsonl"
    errors_path = output / "errors.jsonl"
    existing_result_keys = {r.get("key") for r in _jsonl_read(results_path)}
    returned = []
    for index, unit in enumerate(units, 1):
        key, identity = unit["key"], unit["identity"]
        completed = _completed_run(output, key) if resume else None
        if completed:
            if key not in existing_result_keys:
                compact = {"key": key, "identity": identity, "status": completed["status"]}
                if completed["status"] == "completed":
                    compact["summary"] = _without_samples(completed["summary"])
                else:
                    compact["certificate"] = completed["certificate"]
                _jsonl_append(results_path, compact)
                existing_result_keys.add(key)
            returned.append(completed)
            continue
        inst = dict(loaded)[unit["instance"]]
        model = models[unit["instance"]]
        run_file = output / "runs" / f"{key}.json"
        partial_file = output / "runs" / f"{key}.partial.jsonl"
        batches = _jsonl_read(partial_file) if resume else []
        if not resume and partial_file.exists():
            # Sem resume, começar explicitamente uma nova unidade; nunca misturar amostras.
            # Without resume, explicitly start fresh; never mix samples.
            # Sin resume, comenzar explícitamente de cero; nunca mezclar muestras.
            partial_file.unlink()
        completed_batch_ids = {b["batch"] for b in batches}
        samples = [sample for batch in batches for sample in batch["samples"]]
        batch_metadata = [batch["metadata"] for batch in batches]
        status = "completed"
        start = time.perf_counter()
        try:
            for batch_index in range(unit["batches"]):
                if batch_index in completed_batch_ids:
                    continue
                if verbose:
                    print(f"[{index}/{len(units)}] {unit['instance']} {unit['solver']} seed={unit['seed']} lote/batch/lote={batch_index + 1}/{unit['batches']}", flush=True)
                if unit["solver"] == "sa":
                    n = min(batch_sizes["sa"], num_reads - batch_index * batch_sizes["sa"])
                    new_samples, metadata = solve_sa(model, n, unit["seed"] + batch_index, sweeps, prefer_ocean)
                elif unit["solver"] == "tabu":
                    n = min(batch_sizes["tabu"], num_reads - batch_index * batch_sizes["tabu"])
                    new_samples, metadata = solve_tabu(
                        model, n, unit["seed"] + batch_index, sweeps, tabu_tenure
                    )
                elif unit["solver"] == "local":
                    n = min(batch_sizes["local"], num_reads - batch_index * batch_sizes["local"])
                    new_samples, metadata = solve_local(model, n, unit["seed"] + batch_index, sweeps)
                elif unit["solver"] == "cpsat":
                    new_samples, metadata = solve_cpsat(
                        model, time_limit=cpsat_time_limit, seed=unit["seed"],
                        workers=cpsat_workers, objective_scale=cpsat_objective_scale,
                    )
                elif unit["solver"] == "qpu":
                    n = min(batch_sizes["qpu"], num_reads - batch_index * batch_sizes["qpu"])
                    new_samples, metadata = solve_qpu_batch(
                        model, n, unit["seed"] + batch_index,
                        cache_dir=output / "embeddings", embedding_timeout=embedding_timeout,
                        embedding_threads=embedding_threads, chain_strength=chain_strength,
                        annealing_time_us=annealing_time_us,
                    )
                else:
                    new_samples, metadata = solve_hybrid(model, hybrid_time_limit, label=f"habitat_{key}")
                batch_record = {"key": key, "batch": batch_index, "samples": new_samples, "metadata": metadata}
                _jsonl_append(partial_file, batch_record)
                batches.append(batch_record)
                samples.extend(new_samples)
                batch_metadata.append(metadata)
            summary = summarize_samples(inst, model, samples)
            summary["batch_metadata"] = batch_metadata
            summary["wall_seconds_all_batches"] = time.perf_counter() - start
            summary["qpu_access_us_total"] = sum(m.get("qpu_access_us", 0.0) for m in batch_metadata)
            payload = {"key": key, "identity": identity, "status": "completed", "summary": summary}
            _json_write(run_file, payload)
            if key not in existing_result_keys:
                _jsonl_append(results_path, {"key": key, "identity": identity, "status": "completed", "summary": _without_samples(summary)})
                existing_result_keys.add(key)
            returned.append(payload)
            if verbose:
                best = summary["best_verified"] or summary["best_budget_feasible"]
                print(
                    f"  concluída/done/completada: verificadas/verified/verificadas="
                    f"{summary['verified_candidates']}/{summary['reads']} "
                    f"(reparos/repairs/reparos={summary['slack_repaired_reads']}); "
                    f"células/cells/celdas={best['cells'] if best else None}", flush=True
                )
        except SolverNoSolution as exc:
            # PT: INFEASIBLE é uma prova e pode ser retomado; UNKNOWN sob limite
            # de tempo não é prova e não vira conclusão científica permanente.
            # EN: INFEASIBLE is a proof; UNKNOWN under a time limit is not.
            # ES: INFEASIBLE es una prueba; UNKNOWN bajo límite no lo es.
            result_status = "infeasible" if exc.status == "INFEASIBLE" else "no_solution"
            payload = {"key": key, "identity": identity, "status": result_status, "certificate": exc.metadata}
            _json_write(run_file, payload)
            if key not in existing_result_keys:
                _jsonl_append(results_path, payload)
                existing_result_keys.add(key)
            returned.append(payload)
            if verbose:
                print(f"  {result_status.upper()}: {exc.status}; nenhuma solução / no solution / sin solución", flush=True)
        except Exception as exc:
            status = "failed"
            error = {
                "key": key, "identity": identity, "status": status,
                "error_type": type(exc).__name__, "error": str(exc),
                "completed_batches": len(batches), "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            _jsonl_append(errors_path, error)
            returned.append(error)
            if verbose:
                print(f"  FALHA/ERROR/ERROR: {type(exc).__name__}: {exc}", flush=True)
            if not continue_on_error:
                raise
    return {
        "version": VERSION, "formulation": formulation, "dry_run": False,
        "output_dir": str(output), "results": returned, "total_units": len(units),
        "completed": sum(r.get("status") == "completed" for r in returned),
        "infeasible": sum(r.get("status") == "infeasible" for r in returned),
        "no_solution": sum(r.get("status") == "no_solution" for r in returned),
        "failed": sum(r.get("status") == "failed" for r in returned),
    }
