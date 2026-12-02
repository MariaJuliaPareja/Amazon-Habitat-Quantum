"""Can quantum annealing hardware hold each instance's QUBO? Offline clique-embedding estimate.

The project QUBO is dense (the habitat term couples every pair of cells), so each instance is a
complete graph K_n. This finds a clique embedding (minorminer.busclique) on ideal, defect-free
D-Wave hardware graphs: Pegasus P16 (5,640 qubits, the Advantage topology) and Zephyr Z12 / Z15
with t = 4 (4,800 / 7,440 qubits, the Advantage2 topology). Real chips have missing qubits and
may be smaller, so a successful embedding here is necessary, not sufficient [assumed].
No QPU access or token is used.
Output: results/final/qa_embedding.csv

usage: python -I scripts/qa_embedding.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import dwave_networkx as dnx
from minorminer import busclique

ROOT = Path(__file__).resolve().parents[1]
GRAPHS = {"Pegasus P16": dnx.pegasus_graph(16),
          "Zephyr Z12": dnx.zephyr_graph(12, 4),
          "Zephyr Z15": dnx.zephyr_graph(15, 4)}
SIZES = {"small": 12, "medium": 20, "large chunk": 20, "large (whole map)": 200}

rows = []
for gname, g in GRAPHS.items():
    cache = busclique.busgraph_cache(g)
    largest = len(cache.largest_clique())
    for inst, n in SIZES.items():
        emb = cache.find_clique_embedding(n)
        ok = bool(emb)
        chains = [len(c) for c in emb.values()] if ok else []
        rows.append(dict(hardware=gname, hardware_qubits=g.number_of_nodes(),
                         largest_clique=largest, instance=inst, logical_qubits=n,
                         couplers=n * (n - 1) // 2, embeds=ok,
                         physical_qubits=sum(chains) if ok else None,
                         max_chain=max(chains) if ok else None))
        print(rows[-1], flush=True)
out = ROOT / "results/final/qa_embedding.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
