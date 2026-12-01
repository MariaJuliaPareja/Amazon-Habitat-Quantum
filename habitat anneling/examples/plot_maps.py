#!/usr/bin/env python3
"""Mapa inicial e mapa alocado / Initial and allocated maps / Mapa inicial y mapa asignado.

PT: os pontos são os centroides das células H3; não são os polígonos originais.
EN: points are H3 cell centroids, not the original polygons.
ES: los puntos son centroides de celdas H3, no los polígonos originales.

Exemplos / Examples / Ejemplos:
    python examples/plot_maps.py --instance facil --cells 787 798 799 800 801 803 811
    python examples/plot_maps.py --instance medio --result results/experimento/runs/CHAVE.json
    python examples/plot_maps.py --instance medio --result baselines/forca_bruta_metas_duras.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# PT: permite executar o arquivo diretamente da raiz do pacote.
# EN: allow direct execution from the package root.
# ES: permite ejecutar el archivo directamente desde la raíz del paquete.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from habitat_ising import assess_plan, load_instance, model_from_result, summarize_samples

COLORS = {
    "free": "#E7E1D3", "protected": "#1B9E77", "excluded": "#8C8C8C",
    "selected": "#D95F02", "not_selected": "#F2F2F2",
}


def read_cells(folder: Path) -> list[dict]:
    """PT: lê coordenadas, estados e vizinhos de todas as células.
    EN: read coordinates, status and neighbors for every cell.
    ES: lee coordenadas, estados y vecinos de todas las celdas."""
    with (folder / "cells.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["cell_id"] = int(row["cell_id"])
        row["x_km"] = float(row["x_km"])
        row["y_km"] = float(row["y_km"])
        row["neighbors"] = [int(v) for v in row.get("neighbors", "").split(";") if v]
    return rows


def read_result_payload(path: str | Path, instance: str | None = None) -> dict:
    """PT: lê unidade JSON, JSONL ou o índice de referências exatas.
    EN: read a unit JSON, JSONL or the exact-reference index.
    ES: lee unidad JSON, JSONL o el índice de referencias exactas."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Resultado não encontrado / Result not found / Resultado no encontrado: {path}")
    if path.suffix == ".jsonl":
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            raise ValueError("JSONL vazio / empty / vacío")
        payload = json.loads(lines[-1])
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
    if "instances" in payload:
        if instance is None:
            raise ValueError("Informe a instância para selecionar a referência / Provide the instance to select a reference / Indique la instancia")
        if instance not in payload["instances"]:
            raise ValueError(f"Referência ausente para / Missing reference for / Referencia ausente para: {instance}; disponíveis/available/disponibles={sorted(payload['instances'])}")
        payload = payload["instances"][instance]
    if "summary" not in payload:
        raise ValueError("Use um JSON de unidade ou uma linha results.jsonl / Use a unit JSON or a results.jsonl line / Use un JSON de unidad o una línea results.jsonl")
    return payload


def cells_from_result(path: str | Path, inst=None, model=None) -> tuple[list[int], dict]:
    """PT: prioriza plano verificado; repara folga de resultados antigos se possível.

    A ordem é best_verified → best_budget_feasible → best_by_energy. Para JSONs
    anteriores à v1.4.0, as amostras cruas gravadas são ressumidas sem nova
    amostragem. EN: prefer verified plans and re-summarize legacy raw reads
    without sampling. ES: prioriza planes verificados y resume lecturas antiguas
    sin nuevo muestreo.
    """
    payload = read_result_payload(path, instance=inst.tier if inst is not None else None)
    summary = payload["summary"]
    if "best_verified" not in summary and inst is not None and model is not None and summary.get("all_samples"):
        summary = summarize_samples(inst, model, summary["all_samples"])
    category = "best_verified" if summary.get("best_verified") else (
        "best_budget_feasible" if summary.get("best_budget_feasible") else "best_by_energy"
    )
    best = summary.get(category)
    if not best:
        raise ValueError("O resultado não contém solução / Result has no solution / El resultado no contiene solución")
    details = dict(best)
    details["selection_category"] = category
    return [int(v) for v in best["cells"]], details


def _draw_map(ax, rows: list[dict], selected: set[int], allocated: bool) -> None:
    """PT: desenha vizinhanças antes dos pontos para manter o mapa legível.
    EN: draw adjacencies before points to keep the map readable.
    ES: dibuja adyacencias antes de los puntos para mantener legible el mapa."""
    by_id = {row["cell_id"]: row for row in rows}
    drawn = set()
    for row in rows:
        i = row["cell_id"]
        for j in row["neighbors"]:
            if j not in by_id or (j, i) in drawn:
                continue
            drawn.add((i, j))
            other = by_id[j]
            both_selected = i in selected and j in selected
            protected_contact = allocated and ((i in selected and other["status"] == "protected") or (j in selected and row["status"] == "protected"))
            if both_selected and allocated:
                style = {"color": "#D95F02", "linewidth": 1.5, "alpha": 0.9, "zorder": 1}
            elif protected_contact:
                style = {"color": "#E6AB02", "linewidth": 1.0, "alpha": 0.8, "linestyle": "--", "zorder": 1}
            else:
                style = {"color": "#BDBDBD", "linewidth": 0.35, "alpha": 0.35, "zorder": 0}
            ax.plot([row["x_km"], other["x_km"]], [row["y_km"], other["y_km"]], **style)
    groups = {}
    for row in rows:
        if allocated and row["status"] == "free":
            group = "selected" if row["cell_id"] in selected else "not_selected"
        else:
            group = row["status"] if row["status"] in {"free", "protected", "excluded"} else "excluded"
        groups.setdefault(group, []).append(row)
    order = ["not_selected", "free", "excluded", "protected", "selected"]
    for group in order:
        values = groups.get(group, [])
        if not values:
            continue
        ax.scatter(
            [r["x_km"] for r in values], [r["y_km"] for r in values],
            s=110 if group == "selected" else 75, marker="h", c=COLORS[group],
            edgecolors="white", linewidths=0.55, alpha=1.0, zorder=3 if group == "selected" else 2,
        )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.grid(alpha=0.12, linewidth=0.4)
    ax.spines[["top", "right"]].set_visible(False)


def _draw_audit_panel(ax, audit: dict) -> None:
    """PT: painel numérico com hectares, metas e cada verificação executada.
    EN: numerical panel with hectares, targets and every executed check.
    ES: panel numérico con hectáreas, metas y cada verificación ejecutada."""
    ax.axis("off")
    ax.set_title("Hectares e verificações / Audit / Auditoría", fontsize=14, weight="bold", pad=16)
    labels = {"forest": "Floresta", "flooded_forest": "Fl. alagável", "wetland": "Área úmida", "grassland": "Campo", "savanna": "Savana"}
    y = 0.94
    ax.text(0.0, y, "HECTARES POR HABITAT", fontsize=11, weight="bold", transform=ax.transAxes)
    y -= 0.045
    ax.text(0.0, y, "Habitat          Inicial      Novo     Total      Meta", family="monospace", fontsize=9.2, weight="bold", transform=ax.transAxes)
    y -= 0.035
    for row in audit["habitats"]:
        status = "OK" if row["target_met"] else "—"
        text = (f"{labels.get(row['habitat'], row['habitat']):<14.14} "
                f"{row['initial_protected_ha']:>9.0f} {row['new_selected_ha']:>9.0f} "
                f"{row['total_protected_ha']:>9.0f} {row['target_ha']:>9.0f} {status:>3}")
        ax.text(0.0, y, text, family="monospace", fontsize=9.0, color="#1B9E77" if row["target_met"] else "#333333", transform=ax.transAxes)
        y -= 0.034
    y -= 0.012
    ax.text(0.0, y, f"Novo total selecionado: {audit['total_new_selected_ha']:,.2f} ha", fontsize=10, transform=ax.transAxes)
    y -= 0.034
    ax.text(0.0, y, f"TOTAL PRESERVADO (4 habitats): {audit['total_protected_ha']:,.2f} ha", fontsize=10.5, weight="bold", transform=ax.transAxes)
    y -= 0.034
    budget_suffix = "imposto" if audit.get("budget_enforced", True) else "não imposto"
    ax.text(0.0, y, f"Custo: {audit['cost']:,.2f} | orçamento {audit['budget']:,.2f} ({budget_suffix})" if audit["cost"] is not None else "Custo: inválido", fontsize=9.5, transform=ax.transAxes)
    y -= 0.055
    ax.text(0.0, y, "RESTRIÇÕES DURAS", fontsize=11, weight="bold", transform=ax.transAxes)
    y -= 0.04
    check_labels = {
        "unique_cell_ids": "IDs sem repetição", "valid_free_cell_ids": "IDs livres válidos",
        "binary_variables": "Variáveis binárias", "sample_matches_selected_cells": "Amostra corresponde ao plano",
        "original_budget": "Orçamento original", "quantized_budget_exact": "Orçamento quantizado: uΔ=0",
        "original_habitat_targets": "Metas originais de área (4 habitats)",
        "quantized_habitat_equalities": "Metas quantizadas com folgas exatas",
        "qubo_ising_hamiltonian_consistent": "QUBO = Ising = Hamiltonian",
        "reported_solver_energy_consistent": "Energia informada pelo solver",
    }
    for key, passed in audit["constraint_checks"].items():
        ax.text(0.0, y, f"{'OK' if passed else 'FALHA':<5}  {check_labels.get(key, key)}", fontsize=9.5, color="#1B9E77" if passed else "#C0392B", transform=ax.transAxes)
        y -= 0.033
    y -= 0.012
    ax.text(0.0, y, f"TODAS AS RESTRIÇÕES DURAS: {'SIM' if audit['all_hard_constraints_satisfied'] else 'NÃO'}", fontsize=10.5, weight="bold", color="#1B9E77" if audit["all_hard_constraints_satisfied"] else "#C0392B", transform=ax.transAxes)
    y -= 0.05
    ax.text(0.0, y, f"METAS DE HABITAT: {audit['habitat_targets_met']}/{len(audit['habitats'])}", fontsize=10.5, weight="bold", color="#1B9E77" if audit["all_habitat_targets_met"] else "#B26A00", transform=ax.transAxes)
    y -= 0.034
    ax.text(0.0, y, f"VERIFICAÇÃO COMPLETA: {'SIM' if audit['all_verifications_satisfied'] else 'NÃO'}", fontsize=10.5, weight="bold", color="#1B9E77" if audit["all_verifications_satisfied"] else "#C0392B", transform=ax.transAxes)
    y -= 0.05
    note = ("Metas são restrições duras; objetivo: custo − conectividade.\nOrçamento é imposto somente quando ativado."
            if audit.get("formulation") == "hard_targets_cost_connectivity" else
            "Modo legado: metas e conectividade são suaves;\norçamento é restrição dura.")
    ax.text(0.0, y, note, fontsize=9, color="#555555", transform=ax.transAxes)


def plot_maps(instance="small", cells=None, result=None, output=None, show=False):
    """PT: função chamável no notebook; valide a entrada antes de desenhar.
    EN: notebook-callable function; input is validated before drawing.
    ES: función llamable desde notebook; valida la entrada antes de dibujar.

    Retorna / Returns / Devuelve: caminho do PNG e IDs selecionados.
    """
    if cells is not None and result is not None:
        raise ValueError("Escolha cells ou result, não ambos / Choose cells or result, not both / Elija cells o result, no ambos")
    if cells is None and result is None:
        raise ValueError("Informe cells ou result / Provide cells or result / Indique cells o result")
    inst = load_instance(instance)
    details = None
    payload = None
    if result is not None:
        payload = read_result_payload(result, instance=inst.tier)
        model = model_from_result(inst, payload)
        selected_list, details = cells_from_result(result, inst, model)
    else:
        selected_list = [int(v) for v in cells]
        model = model_from_result(inst, {})
    selected = set(selected_list)
    # PT: IDs inválidos/repetidos não são escondidos; aparecem como FALHA no painel.
    # EN: invalid/duplicate IDs are not hidden; they appear as FAILED in the panel.
    # ES: IDs inválidos/repetidos no se ocultan; aparecen como FALLO en el panel.
    audit = assess_plan(
        inst, selected_list, model,
        sample=details.get("sample") if details else None,
        reported_energy=details.get("energy_reported") if details else None,
    )
    rows = read_cells(inst.folder)
    try:
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError as exc:
        raise RuntimeError("Instale / Install / Instale: python -m pip install matplotlib") from exc
    fig = plt.figure(figsize=(21, 8.2))
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.0, 1.0, 0.88]})
    # PT: margens explícitas separam mapas, painel e legenda.
    # EN: explicit margins separate maps, panel and legend.
    # ES: márgenes explícitos separan mapas, panel y leyenda.
    fig.subplots_adjust(left=0.04, right=0.99, top=0.84, bottom=0.14, wspace=0.17)
    _draw_map(axes[0], rows, set(), allocated=False)
    _draw_map(axes[1], rows, selected, allocated=True)
    _draw_audit_panel(axes[2], audit)
    axes[0].set_title("Situação inicial / Initial state / Situación inicial", fontsize=14, weight="bold")
    axes[1].set_title(f"Alocação: {len(selected)} novas células / selected cells / celdas seleccionadas", fontsize=14, weight="bold")
    if getattr(model, "formulation_mode", "soft") == "hard_targets_cost_connectivity":
        subtitle = f"{inst.name} | metas duras | Δa={model.params.area_delta:g} ha | λ={model.params.lambda_:g} | P_H={model.params.ph:g}"
    else:
        subtitle = f"{inst.name} | legado | Δ={model.params.delta:g} | λ={model.params.lambda_:g} | P_B={model.params.pb:g}"
    if details:
        subtitle += f" | F={details['objective_without_budget']:.6g}"
        subtitle += f" | seleção={details['selection_category']}"
        if details.get("provenance", {}).get("source") == "deterministic_slack_repair":
            subtitle += " | folga reparada; x preservado"
    fig.suptitle(subtitle, fontsize=13)
    handles = [
        Line2D([0], [0], marker="h", color="none", markerfacecolor=COLORS["protected"], markeredgecolor="white", markersize=11, label="Já protegida / Protected / Protegida"),
        Line2D([0], [0], marker="h", color="none", markerfacecolor=COLORS["selected"], markeredgecolor="white", markersize=11, label="Selecionada / Selected / Seleccionada"),
        Line2D([0], [0], marker="h", color="none", markerfacecolor=COLORS["free"], markeredgecolor="white", markersize=11, label="Livre / Free / Libre"),
        Line2D([0], [0], marker="h", color="none", markerfacecolor=COLORS["excluded"], markeredgecolor="white", markersize=11, label="Excluída / Excluded / Excluida"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.39, 0.025), ncol=4, frameon=False)
    output = Path(output) if output else Path(f"mapas_{inst.tier}.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)
    audit_output = output.with_suffix(".audit.json")
    audit_output.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return {
        "output": str(output.resolve()), "audit_output": str(audit_output.resolve()),
        "selected_cells": sorted(selected), "cost": audit["cost"],
        "total_protected_ha": audit["total_protected_ha"],
        "selection_category": details.get("selection_category") if details else "manual_cells",
        "slack_repaired": bool(details and details.get("provenance", {}).get("source") == "deterministic_slack_repair"),
        "failed_hard_checks": [key for key, passed in audit["constraint_checks"].items() if not passed],
        "all_hard_constraints_satisfied": audit["all_hard_constraints_satisfied"],
        "all_habitat_targets_met": audit["all_habitat_targets_met"],
        "all_verifications_satisfied": audit["all_verifications_satisfied"],
    }


def main() -> int:
    """PT/EN/ES: interface de terminal / command-line interface / interfaz de terminal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", default="small", help="facil/small, medio/medium, dificil/large ou caminho / or path / o ruta")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cells", type=int, nargs="+", help="IDs livres selecionados / selected free IDs / IDs libres seleccionados")
    source.add_argument("--result", type=Path, help="JSON da unidade ou results.jsonl / unit JSON or results.jsonl / JSON de unidad o results.jsonl")
    parser.add_argument("--output", type=Path, default=None, help="PNG de saída / output PNG / PNG de salida")
    parser.add_argument("--show", action="store_true", help="Abre janela interativa / open interactive window / abre ventana interactiva")
    args = parser.parse_args()
    try:
        result = plot_maps(args.instance, args.cells, args.result, args.output, args.show)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(2, f"ERRO/ERROR/ERROR: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
