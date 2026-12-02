#!/usr/bin/env python3
"""Atalho para a CLI / CLI shortcut / Atajo para la CLI.

Exemplo / Example / Ejemplo:
    python run.py --instance facil --solver sa --num-reads 1000 --seco
"""

from habitat_ising.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
