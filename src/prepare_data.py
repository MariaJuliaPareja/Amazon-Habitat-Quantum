"""
Data preparation for Rio Quantum Hack 2026 - Challenge 4 (habitat protection).

Reads an instance folder (cells.csv [+ meta.json]) and produces, in
data/processed/<instance>/:

  cells_clean.csv   validated cells with derived columns
  graph.json        free-cell graph: nodes, free-free edges, protected neighbours
  summary.md        instance statistics and validation report
  map.png           hex map (free / protected / excluded)
  problem.npz       (only if meta.json exists) shared QUBO pieces:
                      - coverage + connectivity objective (Q matrix, offset)
                      - costs and budget kept SEPARATE, so each solver
                        encodes the budget its own way:
                          * SA / D-Wave QPU / BF-DCQO -> penalty
                          * D-Wave hybrid CQM          -> native constraint

Usage:
  python src/prepare_data.py data/amazon/small
  python src/prepare_data.py data/amazon/small --beta 0.1 --gamma 0.1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

HABITATS = ["forest", "flooded_forest", "wetland", "grassland", "savanna"]
CELL_AREA_HA = 3600.0  # ~36 km2 hexagon


# --------------------------------------------------------------------------
# Loading and validation
# --------------------------------------------------------------------------
def load_cells(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["neighbors"] = (
        df["neighbors"].fillna("").astype(str)
        .apply(lambda s: [int(v) for v in s.split(";") if v.strip()])
    )
    return df.set_index("cell_id", drop=False)


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of human-readable issues (empty = clean)."""
    issues = []
    ids = set(df.index)

    if df.index.duplicated().any():
        issues.append(f"Duplicated cell_id: {df.index[df.index.duplicated()].tolist()}")

    bad_status = set(df["status"]) - {"free", "protected", "excluded"}
    if bad_status:
        issues.append(f"Unknown status values: {bad_status}")

    if (df["cost"] <= 0).any():
        issues.append(f"Non-positive cost in cells {df.index[df['cost'] <= 0].tolist()}")

    hab_cols = [f"{h}_ha" for h in HABITATS]
    if (df[hab_cols] < 0).any().any():
        issues.append("Negative habitat area found")
    over = df[df[hab_cols].sum(axis=1) > CELL_AREA_HA * 1.05]
    if len(over):
        issues.append(f"Habitat area > cell area in cells {over.index.tolist()}")

    for cid, nbrs in df["neighbors"].items():
        for n in nbrs:
            if n not in ids:
                issues.append(f"Cell {cid} lists neighbour {n} not in instance")
            elif cid not in df.at[n, "neighbors"]:
                issues.append(f"Asymmetric adjacency: {cid} -> {n} but not {n} -> {cid}")
        if len(nbrs) > 6:
            issues.append(f"Cell {cid} has {len(nbrs)} neighbours (>6 for a hexagon)")
    return issues


def load_meta(folder: Path) -> dict | None:
    p = folder / "meta.json"
    return json.loads(p.read_text()) if p.exists() else None


# --------------------------------------------------------------------------
# Derived quantities
# --------------------------------------------------------------------------
def build_graph(df: pd.DataFrame) -> dict:
    free = df[df["status"] == "free"].index.tolist()
    protected = set(df[df["status"] == "protected"].index)
    idx = {cid: k for k, cid in enumerate(free)}  # qubit index

    edges = sorted({
        tuple(sorted((a, b)))
        for a in free for b in df.at[a, "neighbors"] if b in idx
    })
    p = {cid: sum(n in protected for n in df.at[cid, "neighbors"]) for cid in free}
    return {
        "free_cells": free,
        "qubit_index": idx,
        "free_edges": edges,
        "protected_neighbors": p,
    }


def connected_components(nodes, edges) -> list[list[int]]:
    adj = {n: set() for n in nodes}
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    seen, comps = set(), []
    for n in nodes:
        if n in seen:
            continue
        stack, comp = [n], []
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            comp.append(u)
            stack.extend(adj[u] - seen)
        comps.append(sorted(comp))
    return comps


# --------------------------------------------------------------------------
# QUBO pieces (objective only; budget kept separate)
# --------------------------------------------------------------------------
def build_objective(df, graph, meta, beta=0.1, gamma=0.1, weights=None, clip=True):
    """
    Minimise  sum_h w_h (1 - sum_i a_ih x_i / D_h)^2
              - beta  * sum_{(i,j) free edges} x_i x_j
              - gamma * sum_i p_i x_i
    Returns upper-triangular Q (diag = linear terms) and constant offset.
    """
    free = graph["free_cells"]
    idx = graph["qubit_index"]
    n = len(free)
    Q = np.zeros((n, n))
    offset = 0.0

    targets = meta["targets"]
    used = {}
    for h, t in targets.items():
        key = h.replace("_ha", "")
        D = t["target_ha"] - t.get("already_protected_ha", 0.0)
        if D <= 0:
            continue  # target already met
        a = df.loc[free, f"{key}_ha"].to_numpy(dtype=float)
        if clip:
            a = np.minimum(a, D)  # one cell cannot "over-cover" a habitat
        a = a / D
        w = (weights or {}).get(key, 1.0)
        # w (1 - a.x)^2 = w [1 - 2 a.x + sum_i a_i^2 x_i + 2 sum_{i<j} a_i a_j x_i x_j]
        offset += w
        for i in range(n):
            Q[i, i] += w * (a[i] ** 2 - 2 * a[i])
            for j in range(i + 1, n):
                Q[i, j] += 2 * w * a[i] * a[j]
        used[key] = D

    for a_id, b_id in graph["free_edges"]:
        i, j = sorted((idx[a_id], idx[b_id]))
        Q[i, j] -= beta
    for cid, p in graph["protected_neighbors"].items():
        Q[idx[cid], idx[cid]] -= gamma * p

    return Q, offset, used


def energy(Q, offset, x):
    return float(x @ Q @ x + offset)  # Q upper-triangular, x binary


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def plot_map(df: pd.DataFrame, out: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import RegularPolygon

    colors = {"free": "#8FC98F", "protected": "#2E6B3A", "excluded": "#888888"}
    xs, ys = df["x_km"].to_numpy(), df["y_km"].to_numpy()
    # hex radius from the median nearest-neighbour distance
    d = []
    for cid, nbrs in df["neighbors"].items():
        for n in nbrs:
            d.append(np.hypot(df.at[cid, "x_km"] - df.at[n, "x_km"],
                              df.at[cid, "y_km"] - df.at[n, "y_km"]))
    r = (np.median(d) / np.sqrt(3)) if d else 3.5

    big = len(df) > 60
    fig, ax = plt.subplots(figsize=(9, 10) if big else (7.5, 6))
    for _, c in df.iterrows():
        ax.add_patch(RegularPolygon((c.x_km, c.y_km), 6, radius=r * 0.97,
                                    facecolor=colors[c.status], edgecolor="white"))
        ax.text(c.x_km, c.y_km, str(c.cell_id), ha="center", va="center",
                fontsize=5.5 if big else 7, color="white" if c.status != "free" else "black")
    ax.set_xlim(xs.min() - 2 * r, xs.max() + 2 * r)
    ax.set_ylim(ys.min() - 2 * r, ys.max() + 2 * r)
    ax.set_aspect("equal")
    ax.set_xlabel("x (km, east of box centre)")
    ax.set_ylabel("y (km, north of box centre)")
    ax.set_title(title)
    handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in colors.values()]
    ax.legend(handles, colors.keys(), loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def summarise(df, graph, issues, meta, used_D, name) -> str:
    free = df[df["status"] == "free"]
    prot = df[df["status"] == "protected"]
    lines = [f"# Instance: {name}", ""]
    lines += ["## Counts", "",
              f"- Free cells (qubits): **{len(free)}**",
              f"- Protected cells: {len(prot)}",
              f"- Excluded cells: {(df['status'] == 'excluded').sum()}",
              f"- Free-free edges: {len(graph['free_edges'])}",
              ""]
    comps = connected_components(graph["free_cells"], graph["free_edges"])
    lines += [f"- Connected components among free cells: {len(comps)} "
              f"(sizes {[len(c) for c in comps]})",
              f"- Free cells touching a protected cell: "
              f"{sum(v > 0 for v in graph['protected_neighbors'].values())}", ""]

    lines += ["## Costs (free cells)", "",
              f"- Total if all protected: {free['cost'].sum():,.1f}",
              f"- Min / median / max: {free['cost'].min():,.1f} / "
              f"{free['cost'].median():,.1f} / {free['cost'].max():,.1f}", ""]

    lines += ["## Habitat hectares", "", "| Habitat | Free cells | Protected cells |",
              "|---|---|---|"]
    for h in HABITATS:
        lines.append(f"| {h} | {free[f'{h}_ha'].sum():,.1f} | {prot[f'{h}_ha'].sum():,.1f} |")
    lines.append("")

    if meta:
        lines += ["## Budget and targets (meta.json)", "",
                  f"- Budget B: {meta['budget']:,.1f} "
                  f"({meta['budget'] / free['cost'].sum():.1%} of the cost of all free cells)",
                  "", "| Habitat | Target | Already protected | Remaining deficit D_h |",
                  "|---|---|---|---|"]
        for h, t in meta["targets"].items():
            D = t["target_ha"] - t.get("already_protected_ha", 0.0)
            lines.append(f"| {h} | {t['target_ha']:,.1f} | "
                         f"{t.get('already_protected_ha', 0):,.1f} | {D:,.1f} |")
        lines.append("")
    else:
        lines += ["## Budget and targets", "",
                  "**meta.json not found**: QUBO not built (budget and targets missing).", ""]

    lines += ["## Validation", ""]
    lines += [f"- ⚠️ {i}" for i in issues] if issues else ["- ✅ No issues found"]
    n = len(free)
    lines += ["", "## Simulation cost", ""]
    if n <= 30:
        lines += [f"- Statevector for {n} qubits: {16 * 2**n / 2**20:,.1f} MB",
                  f"- Brute force: 2^{n} = {2**n:,} plans"]
    else:
        lines += [f"- {n} qubits: **too large for one circuit** (limit ~30) -> solve in chunks",
                  f"- Brute force: 2^{n} ≈ 10^{n * 0.30103:.0f} plans (infeasible; use MILP as reference)"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance", type=Path, help="folder with cells.csv [+ meta.json]")
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--beta", type=float, default=None,
                    help="free-free adjacency reward (default: src/config.py for this tier)")
    ap.add_argument("--gamma", type=float, default=None,
                    help="reward per protected neighbour (default: src/config.py)")
    args = ap.parse_args()
    tier = C.HAMILTONIAN.get(args.instance.name, C.HAMILTONIAN["large"])
    args.beta = tier["beta"] if args.beta is None else args.beta
    args.gamma = tier["gamma"] if args.gamma is None else args.gamma

    name = args.instance.name
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)

    df = load_cells(args.instance / "cells.csv")
    issues = validate(df)
    meta = load_meta(args.instance)
    graph = build_graph(df)

    clean = df.copy()
    clean["neighbors"] = clean["neighbors"].apply(lambda l: ";".join(map(str, l)))
    clean["protected_neighbors"] = clean.index.map(graph["protected_neighbors"]).fillna(0)
    clean["qubit"] = clean.index.map(graph["qubit_index"])
    clean.to_csv(out / "cells_clean.csv", index=False)

    (out / "graph.json").write_text(json.dumps({
        "free_cells": graph["free_cells"],
        "qubit_index": {str(k): v for k, v in graph["qubit_index"].items()},
        "free_edges": graph["free_edges"],
        "protected_neighbors": {str(k): v for k, v in graph["protected_neighbors"].items()},
    }, indent=2))

    used_D = None
    if meta:
        Q, offset, used_D = build_objective(df, graph, meta, args.beta, args.gamma,
                                            clip=tier["clip_area"])
        free = graph["free_cells"]
        np.savez(out / "problem.npz", Q=Q, offset=offset,
                 cost=df.loc[free, "cost"].to_numpy(dtype=float),
                 budget=float(meta["budget"]), cells=np.array(free),
                 beta=args.beta, gamma=args.gamma)

    (out / "summary.md").write_text(summarise(df, graph, issues, meta, used_D, name),
                                    encoding="utf-8")
    plot_map(df, out / "map.png", f"Instance '{name}': {len(graph['free_cells'])} free cells")
    print(f"Done -> {out}  ({len(issues)} validation issues, meta.json: {'yes' if meta else 'NO'})")


if __name__ == "__main__":
    main()
