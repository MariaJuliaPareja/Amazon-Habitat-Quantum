#!/usr/bin/env python3
"""Verifica equivalências numéricas / Verify numerical equivalences /
Verifica equivalencias numéricas. Não acessa QPU / no QPU / sin QPU."""

import random
import sys
from pathlib import Path

# PT: permite executar este arquivo diretamente da raiz do pacote.
# EN: allow running this file directly from the package root.
# ES: permite ejecutar este archivo directamente desde la raíz del paquete.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from habitat_ising import assert_consistent, build_hard_target_qubo, build_qubo, load_instance


def main() -> None:
    """PT/EN/ES: testa a formulação corrigida e o legado nas três instâncias."""
    for alias in ("small", "medium", "large"):
        inst = load_instance(alias)
        models = [build_hard_target_qubo(inst), build_qubo(inst)]
        for model in models:
            rng = random.Random(123)
            vectors = [[0] * len(model.names), [1] * len(model.names)]
            vectors += [[rng.randrange(2) for _ in model.names] for _ in range(5)]
            for bits in vectors:
                assert_consistent(inst, model, bits)
            mode = getattr(model, "formulation_mode", "soft_habitat_legacy")
            print(alias, mode, model.summary(), "QUBO=Ising=H: OK")


if __name__ == "__main__":
    main()
