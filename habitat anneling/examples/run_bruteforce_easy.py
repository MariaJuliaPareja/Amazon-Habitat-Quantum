#!/usr/bin/env python3
"""Força bruta exata da instância fácil / Exact brute force for the easy instance /
Fuerza bruta exacta de la instancia fácil.

PT: este fluxo pertence SOMENTE ao modo soft_habitat_legacy; para a formulação
corrigida use exact_baseline.py --formulation hard_targets. Enumera as 2^12=4096
seleções. Para cada x, a folga que minimiza |u_Δ| é
calculada analiticamente, portanto a solução é exata sem enumerar 2^9 valores
de y separadamente. EN: enumerate all 4096 selections; optimal slack is found
analytically for each x. ES: enumera las 4096 selecciones; la holgura óptima se
calcula analíticamente para cada x. Não acessa QPU / no QPU / sin QPU.

Exemplo / Example / Ejemplo:
    python examples/run_bruteforce_easy.py --plot
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from habitat_ising import assess_plan, build_qubo, load_instance
from examples.exact_baseline import solve


def run_bruteforce_easy(delta=50.0, lambda_=0.5, alpha=None, pb=None,
                        output="results/forca_bruta_facil.json", plot=False):
    """PT: gera a referência ótima e toda sua auditoria, chamável por notebook.
    EN: generate the optimal reference and full audit, callable from notebooks.
    ES: genera la referencia óptima y toda su auditoría, llamable desde notebook."""
    inst = load_instance("small")
    model = build_qubo(inst, delta=delta, lambda_=lambda_, alpha=alpha, pb=pb)
    started = time.perf_counter()
    exact = solve(inst, model)
    reference = exact["best_verified"] or exact["best_budget_feasible"]
    audit = assess_plan(
        inst, reference["cells"], model, sample=reference["sample"],
        reported_energy=reference["energy_qubo"],
    )
    payload = {
        "key": "bruteforce_small_exact",
        "status": "completed", "exact_enumeration": True,
        "solver": "exhaustive_selection_plus_analytic_optimal_slack",
        "enumerated_selections": exact["enumerated_selections"],
        "enumeration_seconds": exact["seconds"],
        "identity": {
            "instance": "small", "instance_name": inst.name,
            "formulation": "soft_habitat_legacy",
            "solver": "bruteforce", "parameters": model.params.to_dict(),
        },
        "model": model.summary(),
        "summary": {
            "best_verified": reference,
            "best_budget_feasible": reference,
            "best_by_energy": exact["best_energy"],
            "best_energy": exact["best_energy"],
        },
        "audit": audit,
        "optimality_certificate": {
            "all_binary_selection_vectors_checked": True,
            "selection_count": 1 << inst.n,
            "slack_method": "Para cada x, y é a representação binária do inteiro mais próximo do valor que anula u_Δ, limitado ao intervalo representável; isso minimiza P_B u_Δ². / For each x, y encodes the closest feasible integer slack, minimizing P_B u_Δ². / Para cada x, y codifica la holgura entera factible más cercana, minimizando P_B u_Δ².",
            "note": "Otimalidade vale para os dados e pesos gravados neste JSON. / Optimality holds for data and weights recorded in this JSON. / Optimalidad vale para datos y pesos guardados en este JSON.",
        },
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
    print(f"Referência exata / Exact reference / Referencia exacta: {path.resolve()}")
    print(f"Seleções / Selections / Selecciones: {exact['enumerated_selections']}; "
          f"tempo/time/tiempo={exact['seconds']:.3f} s")
    print(f"Células / Cells / Celdas: {reference['cells']}")
    print(f"Fλ={reference['objective_without_budget']:.12g}; "
          f"H={reference['energy_hamiltonian']:.12g}; custo/cost/costo={reference['cost']:.2f}")
    print(f"Restrições duras / Hard constraints / Restricciones duras: "
          f"{audit['all_hard_constraints_satisfied']}; metas/targets/metas="
          f"{audit['habitat_targets_met']}/{len(audit['habitats'])}")
    if plot:
        from examples.plot_maps import plot_maps
        map_path = path.with_suffix(".png")
        plotted = plot_maps("small", result=path, output=map_path)
        print(f"Mapa / Map / Mapa: {plotted['output']}")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delta", type=float, default=50.0)
    parser.add_argument("--lambda", dest="lambda_", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, nargs="+", default=None)
    parser.add_argument("--pb", type=float, default=None)
    parser.add_argument("--output", type=Path, default=Path("results/forca_bruta_facil.json"))
    parser.add_argument("--plot", action="store_true", help="Gera mapa auditado / generate audited map / genera mapa auditado")
    args = parser.parse_args()
    try:
        run_bruteforce_easy(args.delta, args.lambda_, args.alpha, args.pb, args.output, args.plot)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(2, f"ERRO/ERROR/ERROR: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
