"""Write results/manifest.json with the viewer files that exist in results/.

Named files stay in the order the viewer expects. large_cmp_*.csv is whatever is
in the folder, sorted by name. A file that is not on disk is left out.

usage: python scripts/make_manifest.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
NAMED = [
    "classical_large.json",
    "fow_exact_0.json",
    "fow_null_0.json",
    "fow_bfdcqo_0.json",
    "fow_bfdcqo_toolkit_0.json",
    "fow_bfdcqo_toolkit_1.json",
    "fow_bfdcqo_toolkit_2.json",
    "large_benchmark.csv",
    "large_chunks.csv",
]
COMPARE = "LARGE_COMPARE.md"


def manifest_files():
    named = [name for name in NAMED if (RESULTS / name).is_file()]
    cmp_csv = sorted(p.name for p in RESULTS.glob("large_cmp_*.csv") if p.is_file())
    tail = [COMPARE] if (RESULTS / COMPARE).is_file() else []
    return named + cmp_csv + tail


def main():
    files = manifest_files()
    path = RESULTS / "manifest.json"
    path.write_text(json.dumps({"files": files}, indent=2) + "\n", encoding="utf-8")
    print(f"{len(files)} files -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
