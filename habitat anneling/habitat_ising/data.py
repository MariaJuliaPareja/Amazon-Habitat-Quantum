"""Leitura e validação das instâncias / Instance loading and validation /
Carga y validación de instancias.

PT: uma linha de ``cells.csv`` descreve uma célula; apenas células ``free``
recebem variáveis binárias. EN: only ``free`` cells receive binary variables.
ES: solo las celdas ``free`` reciben variables binarias.
"""

from __future__ import annotations

import csv
import json
import math
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HABITAT_COLUMNS = ("forest", "savanna", "flooded_forest", "wetland", "grassland")

# PT: aliases tornam a interface amigável no terminal e no notebook.
# EN: aliases make the CLI and notebook interface forgiving.
# ES: los alias hacen más cómoda la interfaz de terminal y notebook.
INSTANCE_ALIASES = {
    "small": "small", "pequena": "small", "pequeno": "small",
    "facil": "small", "easy": "small", "facil_pequena": "small",
    "medium": "medium", "media": "medium", "medio": "medium",
    "moderada": "medium", "moderate": "medium",
    "large": "large", "grande": "large", "dificil": "large",
    "hard": "large", "difficult": "large",
}


def normalize_text(value: Any) -> str:
    """PT: normaliza caixa, acentos e separadores. EN: normalize case, accents
    and separators. ES: normaliza mayúsculas, acentos y separadores."""
    text = unicodedata.normalize("NFKD", str(value).strip().lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return "_".join(text.replace("-", " ").replace("_", " ").split())


@dataclass(frozen=True)
class Instance:
    """PT: dados derivados, indexados somente pelas células livres.
    EN: derived data indexed only by free cells.
    ES: datos derivados indexados solamente por las celdas libres."""

    name: str
    tier: str
    folder: Path
    cell_ids: tuple[int, ...]
    habitats: tuple[str, ...]
    areas: tuple[tuple[float, ...], ...]  # a[i][h], hectares
    costs: tuple[float, ...]
    budget: float
    targets: tuple[float, ...]
    protected_areas: tuple[float, ...]
    edges: tuple[tuple[int, int], ...]
    protected_neighbors: tuple[int, ...]
    metadata: dict[str, Any]

    @property
    def n(self) -> int:
        """PT/EN/ES: número / number / número de células livres."""
        return len(self.cell_ids)

    @property
    def h(self) -> int:
        """PT/EN/ES: número / number / número de habitats com meta."""
        return len(self.habitats)

    def plan_to_cells(self, x: list[int] | tuple[int, ...]) -> list[int]:
        """PT: converte x em IDs reais. EN: map x to real cell IDs.
        ES: convierte x en identificadores reales de celdas."""
        if len(x) != self.n:
            raise ValueError(f"x deve ter / must have / debe tener {self.n} entradas.")
        return [cell for cell, bit in zip(self.cell_ids, x) if int(bit) == 1]


def project_root() -> Path:
    """PT: raiz do pacote, independentemente do diretório atual.
    EN: package root, independent of the current working directory.
    ES: raíz del paquete, independiente del directorio actual."""
    return Path(__file__).resolve().parent.parent


def available_instances(data_dir: str | Path | None = None) -> list[str]:
    """PT: lista aliases canônicos com dados. EN: list canonical aliases with data.
    ES: enumera los alias canónicos que tienen datos."""
    root = Path(data_dir) if data_dir else project_root() / "data"
    return sorted(p.name for p in root.iterdir() if (p / "cells.csv").is_file()) if root.exists() else []


def resolve_instance_folder(instance: str | Path = "small", data_dir: str | Path | None = None) -> Path:
    """PT: aceita ``small``, ``facil`` ou um caminho com os dois arquivos.
    EN: accept ``small``, ``easy`` or a folder containing both files.
    ES: acepta ``small``, ``facil`` o una carpeta con ambos archivos."""
    raw = Path(instance).expanduser()
    candidates = [raw]
    key = normalize_text(instance)
    canonical = INSTANCE_ALIASES.get(key, key)
    root = Path(data_dir).expanduser() if data_dir else project_root() / "data"
    candidates.extend([root / canonical, root / str(instance)])
    # PT: também aceita a pasta data ou data/amazon usada no projeto original.
    # EN: also accept the original project's data or data/amazon folder.
    # ES: también acepta las carpetas data o data/amazon del proyecto original.
    candidates.extend([root / "amazon" / canonical, raw / canonical])
    for folder in candidates:
        if (folder / "cells.csv").is_file() and (folder / "meta.json").is_file():
            return folder.resolve()
    tried = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Instância não encontrada / Instance not found / Instancia no encontrada: "
        f"{instance!r}. Caminhos tentados / Paths tried / Rutas probadas: {tried}. "
        f"Disponíveis / Available / Disponibles: {available_instances(root)}"
    )


def load_instance(instance: str | Path = "small", data_dir: str | Path | None = None) -> Instance:
    """PT: carrega e valida uma instância sem alterar os dados originais.
    EN: load and validate an instance without modifying source data.
    ES: carga y valida una instancia sin modificar los datos originales."""
    folder = resolve_instance_folder(instance, data_dir)
    with (folder / "cells.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if not rows:
        raise ValueError("cells.csv vazio / empty / vacío")
    free_rows = [row for row in rows if row["status"] == "free"]
    if not free_rows:
        raise ValueError("Sem células livres / No free cells / No hay celdas libres")
    all_ids = [int(row["cell_id"]) for row in rows]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("cell_id duplicado / duplicate / duplicado")
    free_ids = [int(row["cell_id"]) for row in free_rows]
    pos = {cell: i for i, cell in enumerate(free_ids)}
    protected = {int(row["cell_id"]) for row in rows if row["status"] == "protected"}
    neighbors = {
        int(row["cell_id"]): [int(v) for v in row.get("neighbors", "").split(";") if v]
        for row in rows
    }
    edges = sorted({
        (min(pos[i], pos[j]), max(pos[i], pos[j]))
        for i in pos for j in neighbors[i] if j in pos and i != j
    })
    habitats = tuple(meta["targets"])
    unknown = set(habitats) - set(HABITAT_COLUMNS)
    if unknown:
        raise ValueError(f"Habitats desconhecidos / Unknown / Desconocidos: {sorted(unknown)}")
    areas = tuple(tuple(float(row[f"{h}_ha"]) for h in habitats) for row in free_rows)
    costs = tuple(float(row["cost"]) for row in free_rows)
    targets = tuple(float(meta["targets"][h]["target_ha"]) for h in habitats)
    protected_areas = tuple(float(meta["targets"][h]["already_protected_ha"]) for h in habitats)
    p = tuple(sum(j in protected for j in neighbors[cell]) for cell in free_ids)
    inst = Instance(
        name=str(meta.get("name", folder.name)), tier=str(meta.get("tier", folder.name)),
        folder=folder, cell_ids=tuple(free_ids), habitats=habitats, areas=areas,
        costs=costs, budget=float(meta["budget"]), targets=targets,
        protected_areas=protected_areas, edges=tuple(edges), protected_neighbors=p,
        metadata=meta,
    )
    validate_instance(inst)
    return inst


def validate_instance(inst: Instance) -> None:
    """PT: falha cedo em dados que tornariam a normalização ambígua.
    EN: fail early on data that would make normalization ambiguous.
    ES: falla pronto ante datos que harían ambigua la normalización."""
    numeric = [*inst.costs, inst.budget, *inst.targets, *inst.protected_areas]
    numeric += [v for row in inst.areas for v in row]
    if not all(math.isfinite(v) for v in numeric):
        raise ValueError("Dados não finitos / Non-finite data / Datos no finitos")
    if any(v < 0 for v in inst.costs) or inst.budget < 0:
        raise ValueError("Custos/orçamento negativos / Negative costs/budget / Costos/presupuesto negativos")
    for h in inst.habitats:
        if inst.targets[inst.habitats.index(h)] <= inst.protected_areas[inst.habitats.index(h)]:
            raise ValueError(f"Meta já coberta ou inválida para / target invalid for / meta inválida para {h}")
