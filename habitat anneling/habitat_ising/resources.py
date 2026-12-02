"""Relatório de qubits lógicos e físicos / Logical and physical qubit report /
Informe de qubits lógicos y físicos.

PT: qubits físicos de um minor embedding dependem do grafo lógico e da topologia
física disponibilizada pela QPU. Esta função separa o que é exato (QUBO, nós,
acoplamentos e embedding encontrado) do que não pode ser inventado sem topologia.
EN: physical qubits depend on both the logical graph and the QPU topology. This
module separates exact logical resources from embedding results and never fabricates
physical counts without a target graph. ES: los qubits físicos dependen del grafo
lógico y de la topología QPU; no se inventan sin una topología objetivo.
"""

from __future__ import annotations

from pathlib import Path
import time

from .formulation import QUBOModel
from .solvers import (
    complete_embedding_with_isolated_variables, embedding_statistics,
    find_or_load_embedding,
)


def logical_qubit_report(model: QUBOModel) -> dict:
    """PT/EN/ES: recursos exatos do QUBO antes do minor embedding."""
    coefficients = [abs(value) for value in model.qubo.values() if value]
    nonzero_min = min(coefficients, default=None)
    nonzero_max = max(coefficients, default=None)
    report = model.summary()
    report.update({
        "logical_qubits": len(model.names),
        "selection_qubits": model.n,
        "slack_qubits": model.m,
        "logical_couplers": model.num_couplers,
        "coefficient_min_abs_nonzero": nonzero_min,
        "coefficient_max_abs": nonzero_max,
        "coefficient_dynamic_range": (nonzero_max / nonzero_min) if nonzero_min and nonzero_max else None,
        "physical_qubits": None,
        "physical_qubits_status": "not_estimated_without_target_topology",
        "sampling_submitted": False,
    })
    if getattr(model, "formulation_mode", "soft") == "hard_targets_cost_connectivity":
        report.update({
            "connectivity_edge_couplers": len(model.edges),
            "habitat_slack_qubits": sum(section.stop - section.start for section in model.habitat_slack_slices),
            "budget_slack_qubits": 0 if model.budget_slack_slice is None else model.budget_slack_slice.stop - model.budget_slack_slice.start,
        })
    return report


def embedding_qubit_report(
    model: QUBOModel,
    qpu=None,
    target_graph=None,
    cache_dir: str | Path | None = None,
    seed: int = 42,
    timeout: int = 180,
    threads: int = 4,
) -> dict:
    """PT: procura minor embedding; não cria sampler nem submete amostras.

    Se ``qpu`` for fornecido, usa a topologia real do sampler. Se ``target_graph``
    for fornecido, usa essa topologia representativa offline. Se ambos forem
    ``None``, cria um ``DWaveSampler`` somente para obter a topologia; isso pode
    consultar credenciais, mas não envia trabalho de amostragem.
    EN: find an embedding without creating a sampling composite or submitting
    reads. ES: busca un embedding sin crear composite de muestreo ni enviar lecturas.
    """
    report = logical_qubit_report(model)
    if target_graph is not None:
        try:
            import minorminer
        except ImportError as exc:
            raise RuntimeError(
                "minorminer ausente; instale requirements.txt / missing; install requirements.txt / "
                "ausente; instale requirements.txt"
            ) from exc
        start = time.perf_counter()
        embedding = minorminer.find_embedding(
            list(model.to_bqm().quadratic), target_graph,
            random_seed=seed, timeout=timeout, threads=threads,
        )
        if embedding:
            embedding = complete_embedding_with_isolated_variables(
                embedding, model.names, target_graph.nodes()
            )
        stats = {
            "found": bool(embedding), "cache_hit": False, "fingerprint": None,
            "search_seconds": time.perf_counter() - start,
            "seed": seed, "timeout_seconds": timeout, "threads": threads,
            "target_solver": "offline_representative_graph",
            "target_nodes": target_graph.number_of_nodes(),
            "target_edges": target_graph.number_of_edges(),
        }
        if embedding:
            stats.update(embedding_statistics(embedding, len(model.names)))
    else:
        if qpu is None:
            try:
                from dwave.system import DWaveSampler
            except ImportError as exc:
                raise RuntimeError(
                    "QPU/topologia indisponível; instale requirements.txt / "
                    "QPU/topology unavailable; install requirements.txt / "
                    "QPU/topología no disponible; instale requirements.txt"
                ) from exc
            qpu = DWaveSampler()
        embedding, stats = find_or_load_embedding(
            model, qpu, cache_dir=cache_dir, seed=seed, timeout=timeout, threads=threads
        )
    report["embedding"] = stats
    report["target_solver"] = stats.get("target_solver")
    report["target_nodes"] = stats.get("target_nodes")
    report["target_edges"] = stats.get("target_edges")
    report["embedding_found"] = bool(stats.get("found"))
    report["embedding_cache_hit"] = bool(stats.get("cache_hit"))
    report["embedding_search_seconds"] = stats.get("search_seconds")
    if stats.get("found"):
        report.update({
            "physical_qubits": stats.get("physical_qubits"),
            "expansion_factor": stats.get("expansion_factor"),
            "mean_chain_length": stats.get("mean_chain_length"),
            "max_chain_length": stats.get("max_chain_length"),
            "physical_qubits_status": "exact_for_target_embedding",
        })
    else:
        report["physical_qubits_status"] = "embedding_not_found"
    report["sampling_submitted"] = False
    return report
