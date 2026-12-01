#!/usr/bin/env python3
"""Compara uma run à força bruta / Compare a run with brute force /
Compara una ejecución con fuerza bruta.

PT: a referência padrão contém os ótimos corrigidos de small e medium. Para o
baseline antigo, indique baselines/forca_bruta_facil.json explicitamente.
EN: the default reference contains corrected small and medium optima.
ES: la referencia predeterminada contiene los óptimos corregidos small y medium.

Exemplo / Example / Ejemplo:
    python examples/compare_to_baseline.py --result results/sem_qpu/runs/CHAVE.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from habitat_ising import compare_run_to_baseline
from examples.plot_maps import read_result_payload


def compare_files(baseline, result, output=None):
    """PT: valida instância/pesos e calcula gaps absolutos e relativo.
    EN: validate instance/weights and calculate absolute and relative gaps.
    ES: valida instancia/pesos y calcula gaps absolutos y relativo."""
    candidate_payload = read_result_payload(result)
    candidate_instance = candidate_payload.get("identity", {}).get("instance")
    baseline_payload = read_result_payload(baseline, instance=candidate_instance)
    comparison = compare_run_to_baseline(candidate_payload, baseline_payload)
    text = json.dumps(comparison, ensure_ascii=False, indent=2, allow_nan=False)
    print(text)
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        temporary.replace(path)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path(__file__).resolve().parent.parent / "baselines" / "forca_bruta_metas_duras.json")
    parser.add_argument("--result", type=Path, required=True, help="JSON de unidade ou results.jsonl / unit JSON or results.jsonl / JSON de unidad o results.jsonl")
    parser.add_argument("--output", type=Path, default=None, help="Salva comparação JSON / save comparison JSON / guarda comparación JSON")
    args = parser.parse_args()
    try:
        compare_files(args.baseline, args.result, args.output)
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        parser.exit(2, f"ERRO/ERROR/ERROR: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
