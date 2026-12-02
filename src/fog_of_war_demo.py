"""
Fog-of-War chunk exploration on a real instance, rendered as a GIF.

Until meta.json is available, budget and targets are PROXIES built with the
rule stated in the challenge:
  * target_h  = 30 % of each habitat in the landscape
  * budget B  = 60 % of the cheapest way to meet all targets
                (here: LP-relaxation lower bound of that cost)

Each chunk (<= CHUNK cells, including SWAP already-protected cells that can be
released) is solved EXACTLY with the budget as a hard constraint. In the
"explore" phase a chunk may spend at most CAP of the free budget (plus what it
already holds); a final "fill" phase drops the cap to use any money left. This stands in for BF-DCQO until the Ket implementation exists.

Usage:
  python src/fog_of_war_demo.py data/amazon/large --out figures/fog_of_war_large.gif
  python src/fog_of_war_demo.py data/amazon/large --export results/fow_exact_0.json
"""
from __future__ import annotations

import argparse
import heapq
import inspect
import io
import json
import sys
import time
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, RegularPolygon
from PIL import Image
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).parent))
from prepare_data import build_graph, build_objective, load_cells  # noqa: E402

HABS = ["forest", "flooded_forest", "wetland", "grassland"]
CHUNK = 20          # qubits per chunk (2^20 plans solved exactly)
VIEW = 2            # initial visibility radius around reserves (in hexes)
SWAP = 8            # protected cells re-opened in every chunk (budget can move)
CAP = 0.5           # a chunk may spend at most CAP x the free budget (+ what it already holds)
TABU = 3            # how many recent chunks stay tabu
PATIENCE = 8        # stop after this many chunks without improvement
MAX_ITERS = 60

INK, MUTED = "#1F2328", "#5B6169"
COL = dict(protected="#2E6B3A", selected="#7CC47F", visible="#F3EFE4",
           fog="#C3C7CD", chunk="#3E8EDE", edge="#1B5FA8", changed="#C0392B")
# Certified optimum on the large instance (MILP). Overridden by results/classical_large.json.
H_STAR = -1.888052
ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ proxy meta
def proxy_meta(df):
    prot = df["status"] == "protected"
    free_df = df[df["status"] == "free"]
    targets = {}
    for h in HABS:
        total = df[f"{h}_ha"].sum()
        targets[h] = {"target_ha": 0.30 * total,
                      "already_protected_ha": df.loc[prot, f"{h}_ha"].sum()}
    # cheapest way to meet all targets (LP relaxation): min c.x  s.t.  A x >= deficit
    A, b = [], []
    for h, t in targets.items():
        D = t["target_ha"] - t["already_protected_ha"]
        if D > 0:
            A.append(-free_df[f"{h}_ha"].to_numpy())
            b.append(-D)
    res = linprog(free_df["cost"].to_numpy(), A_ub=np.array(A), b_ub=np.array(b),
                  bounds=(0, 1), method="highs")
    return {"budget": 0.60 * res.fun, "targets": targets, "min_cost_lp": res.fun}


# ------------------------------------------------------------------ explorer
class FogOfWar:
    def __init__(self, df, meta=None, beta=0.05, gamma=0.05, swap=SWAP, cap=CAP):
        self.swap, self.cap = swap, cap
        self.df = df
        self.meta = meta if meta is not None else proxy_meta(df)
        self.is_proxy = meta is None
        self.g = build_graph(df)
        Q, self.offset, self.D = build_objective(df, self.g, self.meta, beta, gamma)
        self.S = (Q + Q.T) / 2                       # symmetric: x^T S x = x^T Q x
        self.free = self.g["free_cells"]
        self.qi = self.g["qubit_index"]
        self.n = len(self.free)
        self.cost = df.loc[self.free, "cost"].to_numpy(float)
        self.B = self.meta["budget"]
        self.hab = {h: df.loc[self.free, f"{h}_ha"].to_numpy(float) for h in HABS}
        self.nbr = {self.qi[c]: [self.qi[n] for n in df.at[c, "neighbors"] if n in self.qi]
                    for c in self.free}
        # all cells (incl. protected) for visibility
        prot_ids = df.index[df["status"] == "protected"].tolist()
        dist = {c: 0 for c in prot_ids}
        frontier = list(prot_ids)
        for d in range(1, VIEW + 1):
            nxt = []
            for c in frontier:
                for n in df.at[c, "neighbors"]:
                    if n not in dist:
                        dist[n] = d
                        nxt.append(n)
            frontier = nxt
        self.visible = {self.qi[c] for c in dist if c in self.qi}
        self.x = np.zeros(self.n, bool)
        # budget price so that roughly half of the cells look attractive at the start
        d0 = self._delta_obj(np.arange(self.n))
        self.mu = float(np.median(-d0 / (self.cost / self.B)))

    def energy(self, x=None):
        x = self.x if x is None else x
        xf = x.astype(float)
        return float(xf @ self.S @ xf + self.offset)

    def _delta_obj(self, idx):
        xf = self.x.astype(float)
        out = []
        for i in idx:
            v = xf[i]
            field = self.S[i] @ xf - self.S[i, i] * v
            out.append((1 - 2 * v) * (self.S[i, i] + 2 * field))
        return np.array(out)

    def delta(self, idx):
        idx = np.asarray(list(idx))
        sign = 1 - 2 * self.x[idx].astype(float)
        return self._delta_obj(idx) + self.mu * sign * self.cost[idx] / self.B

    def grow(self, tabu):
        """Chunk = connected region grown from the best visible candidate
        + the SWAP currently-protected cells whose removal looks best, so the
        solver can move budget from weak past choices to new areas."""
        cand = [i for i in self.visible if i not in tabu and not self.x[i]]
        if not cand:
            return None, []
        d = dict(zip(cand, self.delta(cand)))
        seed = min(cand, key=d.get)
        sel = np.where(self.x)[0]
        swap = []
        if len(sel):
            ds = self.delta(sel)
            swap = [int(i) for i in sel[np.argsort(ds)][:self.swap]]
        order, seen, heap = [seed], {seed} | set(swap), []
        limit = CHUNK - len(swap)

        def push(u):
            for v in self.nbr[u]:
                self.visible.add(v)                      # reveal the fog
                if v not in seen and v not in tabu:
                    seen.add(v)
                    heapq.heappush(heap, (float(self.delta([v])[0]), v))
        push(seed)
        while heap and len(order) < limit:
            _, u = heapq.heappop(heap)
            order.append(u)
            push(u)
        return seed, order + swap

    def solve_chunk(self, chunk):
        """Exact solve of the chunk with the budget as a hard constraint."""
        c = np.array(chunk)
        others = np.setdiff1d(np.arange(self.n), c)
        xo = self.x[others].astype(float)
        B_rest = self.B - self.cost[others] @ xo
        if self.cap is not None:
            # budget cap: keep what the chunk already holds, plus at most CAP of the free money
            held = self.cost[c] @ self.x[c]
            free_money = self.B - self.cost @ self.x
            B_rest = min(B_rest, held + self.cap * free_money)
        k = len(c)
        Y = ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1).astype(np.float32)
        Scc = self.S[np.ix_(c, c)].astype(np.float32)
        lin = 2 * (self.S[np.ix_(c, others)] @ xo).astype(np.float32)
        E = np.einsum("ij,jk,ik->i", Y, Scc, Y) + Y @ lin
        feasible = Y @ self.cost[c].astype(np.float32) <= B_rest + 1e-6
        E[~feasible] = np.inf
        best = Y[int(np.argmin(E))].astype(bool)
        new = self.x.copy()
        new[c] = best
        return new

    def coverage(self):
        out = {}
        for h in HABS:
            t = self.meta["targets"][h]
            got = t["already_protected_ha"] + self.hab[h] @ self.x
            out[h] = got / t["target_ha"]
        return out


def hex_radius(df):
    """Centre-to-vertex radius (km), from the same neighbour spacing render() uses."""
    nn = []
    for cid, nbrs in df["neighbors"].items():
        for n in nbrs[:1]:
            nn.append(float(np.hypot(*(df.loc[cid, ["x_km", "y_km"]].to_numpy(float)
                                       - df.loc[n, ["x_km", "y_km"]].to_numpy(float)))))
    if not nn:
        return 3.6 / np.sqrt(3)
    return float(np.median(nn) / np.sqrt(3))


def _coverage_detail(fw, x=None):
    x = fw.x if x is None else x
    out = {}
    for h in HABS:
        t = fw.meta["targets"][h]
        ha = float(t["already_protected_ha"] + fw.hab[h] @ x)
        tgt = float(t["target_ha"])
        out[h] = {"ha": round(ha, 4), "pct": round(ha / tgt, 6) if tgt else None}
    return out


def _chunk_cap(fw, chunk):
    """Spending cap in force for this chunk: held + CAP * free money. None in the fill phase."""
    if fw.cap is None:
        return None
    c = np.asarray(list(chunk), dtype=int)
    held = float(fw.cost[c] @ fw.x[c])
    free_money = float(fw.B - fw.cost @ fw.x)
    return round(held + float(fw.cap) * free_money, 4)


def _block_counts(fw, x=None):
    """Connected components of selected cells. A block touches a reserve when any
    of its cells is adjacent to an already-protected cell."""
    x = fw.x if x is None else np.asarray(x)
    selected = [int(fw.free[i]) for i in range(fw.n) if x[i]]
    sel = set(selected)
    protected = set(int(c) for c in fw.df.index[fw.df["status"] == "protected"])
    adj = {c: [] for c in selected}
    touches = set()
    for c in selected:
        for n in fw.df.at[c, "neighbors"]:
            n = int(n)
            if n in sel and n != c:
                adj[c].append(n)
            if n in protected:
                touches.add(c)
    seen, n_touch, n_iso, iso_cells = set(), 0, 0, []
    for c in selected:
        if c in seen:
            continue
        stack, comp = [c], []
        seen.add(c)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        if any(u in touches for u in comp):
            n_touch += 1
        else:
            n_iso += 1
            iso_cells.extend(comp)
    return {
        "n_selected": len(selected),
        "blocks_touching_reserve": n_touch,
        "isolated_blocks": n_iso,
        "isolated_cells": sorted(iso_cells),
    }


def _delta_list(fw):
    """Energy impact ΔH of flipping each free cell, in qubit order."""
    d = fw._delta_obj(np.arange(fw.n))
    return [round(float(v), 6) for v in d]


def _first_existing(*rels):
    for rel in rels:
        for base in (Path.cwd(), ROOT):
            p = base / rel
            if p.is_file():
                return p
    return None


def _nested_get(data, *keys):
    """First present value under these keys, at the top or one named level down."""
    if not isinstance(data, dict):
        return None
    for k in keys:
        if k in data and data[k] is not None:
            return data[k]
    buckets = ("milp", "exact", "optimum", "certified", "reference",
               "sa", "SA", "simulated_annealing", "global_sa")
    for name in buckets:
        inner = data.get(name)
        if isinstance(inner, dict):
            for k in keys:
                if k in inner and inner[k] is not None:
                    return inner[k]
    return None


def _as_cell_ids(value, free_ids):
    if value is None:
        return None
    if isinstance(value, dict):
        ids = []
        for k, v in value.items():
            try:
                cid = int(k)
            except (TypeError, ValueError):
                continue
            if v in (1, True) or v == 1.0:
                ids.append(cid)
        return sorted(ids) or None
    if not isinstance(value, list) or not value:
        return None
    if isinstance(value[0], dict):
        ids = []
        for item in value:
            if "cell_id" in item:
                ids.append(int(item["cell_id"]))
            elif "id" in item:
                ids.append(int(item["id"]))
        return sorted(ids) or None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        return None
    nums = [float(v) for v in value]
    if free_ids and len(nums) == len(free_ids) and all(v in (0.0, 1.0) for v in nums):
        return [int(free_ids[i]) for i, v in enumerate(nums) if v == 1.0]
    return sorted(int(v) for v in nums)


def _extract_sa(data):
    sa = _nested_get(data, "sa_best", "SA_best", "sa_H", "global_sa", "simulated_annealing")
    if isinstance(sa, dict):
        sa = _nested_get(sa, "H", "best", "energy", "H_best", "objective")
    if isinstance(sa, (int, float)) and not isinstance(sa, bool):
        return float(sa)
    return None


def load_reference(free_ids=None):
    """Certified optimum H*, global SA best, and the optimum plan's cell ids if a file has them."""
    ref = {
        "H_star": H_STAR,
        "H_star_method": "MILP",
        "H_star_file": "results/classical_large.json",
        "sa_best": None,
        "optimum_cells": None,
    }
    path = _first_existing("results/classical_large.json")
    if path is not None:
        data = json.loads(path.read_text())
        h = _nested_get(data, "H_star", "H", "objective", "energy", "best_H")
        if isinstance(h, (int, float)) and not isinstance(h, bool):
            ref["H_star"] = float(h)
        cells = _as_cell_ids(
            _nested_get(data, "optimum_cells", "optimal_cells", "selected", "plan",
                        "solution", "cell_ids", "cells"),
            free_ids)
        if cells:
            ref["optimum_cells"] = cells
        sa = _extract_sa(data)
        if sa is not None:
            ref["sa_best"] = sa
    if ref["sa_best"] is None:
        results = ROOT / "results"
        if results.is_dir():
            for p in sorted(results.glob("*.json")):
                if p.name.startswith("fow_") or p.name == "classical_large.json":
                    continue
                try:
                    sa = _extract_sa(json.loads(p.read_text()))
                except (OSError, json.JSONDecodeError):
                    continue
                if sa is not None:
                    ref["sa_best"] = sa
                    break
    return ref


class RunRecorder:
    """Snapshots each chunk from the on_load / on_solved callbacks. Does not steer the search."""

    def __init__(self, fw, solver):
        self.fw = fw
        self.solver = solver
        self.prev_visible = {int(q) for q in fw.visible}
        self.pending = None
        self.t0 = None
        self.steps = []
        blocks = _block_counts(fw)
        self.initial = {
            "visible": sorted(int(fw.free[q]) for q in self.prev_visible),
            "selected": sorted(int(fw.free[i]) for i in range(fw.n) if fw.x[i]),
            "H": round(float(fw.energy()), 10),
            "budget_spent": round(float(fw.cost @ fw.x), 4),
            "coverage": _coverage_detail(fw),
            "isolated_blocks": blocks["isolated_blocks"],
            "blocks_touching_reserve": blocks["blocks_touching_reserve"],
            "n_selected": blocks["n_selected"],
            "isolated_cells": blocks["isolated_cells"],
            "delta": _delta_list(fw),
        }

    def on_load(self, it, seed, chunk, tabu, phase):
        fw = self.fw
        now = {int(q) for q in fw.visible}
        revealed = now - self.prev_visible
        self.prev_visible = set(now)
        chunk_q = [int(q) for q in chunk]
        swap_q = [q for q in chunk_q if fw.x[q]]
        self.pending = {
            "step": int(it),
            "phase": phase,
            "seed": int(fw.free[int(seed)]),
            "chunk": [int(fw.free[q]) for q in chunk_q],
            "swap": [int(fw.free[q]) for q in swap_q],
            "revealed": sorted(int(fw.free[q]) for q in revealed),
            "visible": sorted(int(fw.free[q]) for q in now),
            "tabu": sorted(int(fw.free[int(q)]) for q in tabu),
            "chunk_cap": _chunk_cap(fw, chunk_q),
        }

    def mark_solve_start(self):
        self.t0 = time.perf_counter()

    def on_solved(self, it, chunk, changed, tabu, phase):
        fw = self.fw
        wall = time.perf_counter() - self.t0
        changed = [int(q) for q in changed]
        added = sorted(int(fw.free[q]) for q in changed if fw.x[q])
        removed = sorted(int(fw.free[q]) for q in changed if not fw.x[q])
        blocks = _block_counts(fw)
        step = dict(self.pending)
        step.update({
            "selected": sorted(int(fw.free[i]) for i in range(fw.n) if fw.x[i]),
            "added": added,
            "removed": removed,
            "H": round(float(fw.energy()), 10),
            "budget_spent": round(float(fw.cost @ fw.x), 4),
            "coverage": _coverage_detail(fw),
            "isolated_blocks": blocks["isolated_blocks"],
            "blocks_touching_reserve": blocks["blocks_touching_reserve"],
            "n_selected": blocks["n_selected"],
            "isolated_cells": blocks["isolated_cells"],
            "solver": self.solver,
            "wall_s": round(wall, 4),
            "delta": _delta_list(fw),
        })
        self.steps.append(step)


def build_payload(fw, rec, solver, seed, instance_name, reference):
    df = fw.df
    drawn_r = hex_radius(df) * 0.98
    cells = []
    for cid, row in df.iterrows():
        cells.append({
            "id": int(cid),
            "x": round(float(row.x_km), 6),
            "y": round(float(row.y_km), 6),
            "cost": round(float(row.cost), 4),
            "ha": {h: round(float(row[f"{h}_ha"]), 4) for h in HABS},
            "status": str(row.status),
            "neighbours": [int(n) for n in row.neighbors],
        })
    meta = fw.meta
    min_cost = meta.get("min_cost_all_targets", meta.get("min_cost_lp"))
    beta = inspect.signature(FogOfWar.__init__).parameters["beta"].default
    gamma = inspect.signature(FogOfWar.__init__).parameters["gamma"].default
    return {
        "solver": solver,
        "seed": int(seed),
        "instance": {
            "name": instance_name,
            "hex_radius": round(float(drawn_r), 6),
            "cells": cells,
            "free_ids": [int(c) for c in fw.free],
            "budget": round(float(fw.B), 4),
            "targets": {
                h: {"target_ha": round(float(t["target_ha"]), 4),
                    "already_protected_ha": round(float(t.get("already_protected_ha", 0.0)), 4)}
                for h, t in meta["targets"].items()
            },
            "min_cost_all_targets": None if min_cost is None else round(float(min_cost), 4),
            "params": {
                "chunk": CHUNK, "swap": int(fw.swap),
                "cap": None if fw.cap is None else float(fw.cap),
                "tabu": TABU, "patience": PATIENCE, "view": VIEW,
                "beta": float(beta), "gamma": float(gamma),
            },
        },
        "reference": reference,
        "initial": rec.initial,
        "steps": rec.steps,
    }


# ------------------------------------------------------------------ rendering
def render(fw, ax_map, ax_hud, state, title, energies):
    df = fw.df
    ax_map.clear()
    ax_hud.clear()
    xy = df[["x_km", "y_km"]].to_numpy()
    r = hex_radius(df)

    chunk = set(state.get("chunk", []))
    changed = set(state.get("changed", []))
    tabu = set(state.get("tabu", []))
    for cid, row in df.iterrows():
        q = fw.qi.get(cid)
        if row.status == "protected":
            fc, hatch = COL["protected"], None
        elif q in chunk and state.get("phase") == "load":
            fc, hatch = COL["chunk"], None
        elif q is not None and fw.x[q]:
            fc, hatch = COL["selected"], None
        elif q is not None and q in fw.visible:
            fc, hatch = COL["visible"], None
        else:
            fc, hatch = COL["fog"], "////"
        ax_map.add_patch(RegularPolygon((row.x_km, row.y_km), 6, radius=r * 0.98,
                                        orientation=0, facecolor=fc, edgecolor="white",
                                        linewidth=0.6, hatch=hatch))
        if q in chunk:
            ax_map.add_patch(RegularPolygon((row.x_km, row.y_km), 6, radius=r * 0.98,
                                            orientation=0, fill=False,
                                            edgecolor=COL["edge"], linewidth=1.8, zorder=3))
        if q in changed:
            ax_map.add_patch(RegularPolygon((row.x_km, row.y_km), 6, radius=r * 0.62,
                                            orientation=0, fill=False,
                                            edgecolor=COL["changed"], linewidth=1.6, zorder=4))
        if q in tabu and q not in chunk:
            ax_map.add_patch(RegularPolygon((row.x_km, row.y_km), 6, radius=r * 0.98,
                                            orientation=0, fill=False, edgecolor=INK,
                                            linewidth=0.3, hatch="..", zorder=2))
    if state.get("seed") is not None:
        sx, sy = df.loc[fw.free[state["seed"]], ["x_km", "y_km"]]
        ax_map.plot(sx, sy, "*", ms=15, color="#F2C14E", mec=INK, mew=0.8, zorder=6)

    ax_map.set_xlim(xy[:, 0].min() - 2 * r, xy[:, 0].max() + 2 * r)
    ax_map.set_ylim(xy[:, 1].min() - 2 * r, xy[:, 1].max() + 2 * r)
    ax_map.set_aspect("equal")
    ax_map.axis("off")
    ax_map.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK)
    ax_map.legend(handles=[
        Patch(fc=COL["protected"], label="already protected"),
        Patch(fc=COL["selected"], label="protected by us"),
        Patch(fc=COL["visible"], ec="#BBB", label="visible, not protected"),
        Patch(fc=COL["fog"], hatch="////", ec="white", label="fog"),
        Patch(fc=COL["chunk"], ec=COL["edge"], label="active chunk (qubits)"),
        Patch(fc="none", ec=COL["changed"], lw=1.6, label="decision changed"),
        Patch(fc="white", ec=INK, hatch="..", lw=0.3, label="tabu (recently solved)"),
        plt.Line2D([], [], marker="*", ls="", ms=11, color="#F2C14E", mec=INK, label="seed"),
    ], loc="lower left", bbox_to_anchor=(0.0, -0.02), fontsize=8, frameon=False, ncol=2)

    # ---- HUD
    ax_hud.axis("off")
    ax_hud.set_xlim(0, 1)
    ax_hud.set_ylim(0, 1)
    ax_hud.text(0, 0.98, "HUD", fontsize=13, fontweight="bold", color=INK, va="top")
    spent = fw.cost @ fw.x
    rows = [("budget used", spent / fw.B, "#8A8577")] + [
        (h.replace("_", " "), v, "#3E8EDE") for h, v in fw.coverage().items()]
    y = 0.88
    for label, v, colr in rows:
        ax_hud.text(0, y + 0.028, label, fontsize=9, color=INK)
        ax_hud.text(1, y + 0.028, f"{100 * v:.0f}%", fontsize=9, color=INK, ha="right")
        ax_hud.add_patch(plt.Rectangle((0, y), 1, 0.022, fc="#E8E6E1", ec="none"))
        ax_hud.add_patch(plt.Rectangle((0, y), min(v, 1.0), 0.022, fc=colr, ec="none"))
        if label != "budget used":
            ax_hud.axvline(1.0, ymin=y, ymax=y + 0.022, color=INK, lw=1)
        y -= 0.085
    ax_hud.text(0, y + 0.02, "coverage bars: % of target (with existing reserves)",
                fontsize=7.5, color=MUTED)

    # energy curve
    ins = ax_hud.inset_axes([0.0, 0.08, 1.0, 0.28])
    ins.plot(range(len(energies)), energies, "-o", ms=3, color=COL["edge"])
    ins.set_xlim(-0.5, max(len(energies) - 1, 5) + 0.5)
    ins.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ins.set_title("objective H (lower is better)", fontsize=9, color=INK, loc="left")
    ins.tick_params(labelsize=7)
    ins.set_xlabel("chunk", fontsize=8)
    for s in ("top", "right"):
        ins.spines[s].set_visible(False)
    ax_hud.text(0, 0.0, f"chunks solved: {len(energies) - 1}\n"
                f"visible cells: {len(fw.visible)} / {fw.n}", fontsize=8.5, color=MUTED,
                va="bottom")


def explore(fw, energies, on_load=None, on_solved=None):
    """Phase 1 'explore': chunks with the budget cap.
    Phase 2 'fill'   : same loop without the cap, to use any money left."""
    it = 0
    for phase, cap in (("explore", fw.cap), ("fill", None)):
        fw_cap, fw.cap = fw.cap, cap
        recent, best, stall = [], fw.energy(), 0
        while it < MAX_ITERS:
            it += 1
            tabu = {q for ch in recent for q in ch}
            seed, chunk = fw.grow(tabu)
            if not chunk:
                break
            if on_load:
                on_load(it, seed, chunk, tabu, phase)
            new = fw.solve_chunk(chunk)
            changed = [q for q in chunk if new[q] != fw.x[q]]
            fw.x = new
            e = fw.energy()
            energies.append(e)
            if on_solved:
                on_solved(it, chunk, changed, tabu, phase)
            recent = (recent + [chunk[:CHUNK - fw.swap]])[-TABU:]
            if e < best - 1e-9:
                best, stall = e, 0
            else:
                stall += 1
                if stall >= PATIENCE:
                    break
        fw.cap = fw_cap
    return energies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instance", type=Path)
    ap.add_argument("--out", type=Path, default=None,
                    help="GIF path. Default figures/fog_of_war_large.gif when --export is omitted")
    ap.add_argument("--export", type=Path, default=None,
                    help="write one run JSON, e.g. results/fow_<solver>_<seed>.json")
    ap.add_argument("--solver", choices=["exact", "bfdcqo", "null"], default="exact",
                    help="chunk solver: exact brute force, BF-DCQO on Ket, or a null model")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    write_gif = args.out is not None or args.export is None
    out_path = args.out if args.out is not None else Path("figures/fog_of_war_large.gif")

    df = load_cells(args.instance / "cells.csv")
    meta_path = args.instance / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    fw = FogOfWar(df, meta)
    if args.solver == "bfdcqo":
        from bf_dcqo import solve_chunk_bfdcqo
        calls = iter(range(10 ** 6))
        fw.solve_chunk = lambda ch: solve_chunk_bfdcqo(fw, ch, n_iter=6,
                                                       seed=args.seed * 1000 + next(calls))
    elif args.solver == "null":
        # Null model: the explorer still reveals the map, but the chunk is not re-solved.
        fw.solve_chunk = lambda ch, fw=fw: fw.x.copy()
    print(f"{'PROXY' if fw.is_proxy else 'official'} budget B = {fw.B:,.1f}; mu = {fw.mu:.3f}")

    rec = RunRecorder(fw, args.solver)
    energies = [fw.energy()]
    frames, durations = [], []

    if write_gif:
        fig = plt.figure(figsize=(11, 8.2), dpi=90)
        ax_map = fig.add_axes([0.01, 0.06, 0.66, 0.86])
        ax_hud = fig.add_axes([0.71, 0.08, 0.26, 0.82])
        fig.suptitle("Fog-of-War exploration — instance 'large' (200 free cells)",
                     fontsize=14, fontweight="bold", color=INK, y=0.985)
        src = ("Proxy budget/targets (challenge rule; meta.json pending)" if fw.is_proxy
               else f"Official meta.json: budget B = {fw.B:,.1f}, targets = 30% of each habitat")
        if args.solver == "bfdcqo":
            how = "Chunks solved with BF-DCQO on Ket (simulator)."
        elif args.solver == "null":
            how = "Null model: each chunk is left unchanged."
        else:
            how = "Exact chunk solve (classical brute force), not quantum."
        fig.text(0.01, 0.012, f"{src}. Chunks of {CHUNK} cells ({fw.swap} re-opened for swaps), "
                 f"budget cap {fw.cap:.0%} of free money, then a fill pass. {how}",
                 fontsize=8, color=MUTED)

        def snap(ms):
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=90)
            buf.seek(0)
            frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=128))
            durations.append(ms)

        render(fw, ax_map, ax_hud, {}, "Start: only the area around reserves is visible", energies)
        snap(1800)
    else:
        fig = ax_map = ax_hud = None

        def snap(ms):
            return None

    def on_load(it, seed, chunk, tabu, phase):
        rec.on_load(it, seed, chunk, tabu, phase)
        if write_gif:
            render(fw, ax_map, ax_hud, {"phase": "load", "chunk": chunk, "seed": seed, "tabu": tabu},
                   f"Chunk {it} ({phase}): discover → load {len(chunk)} cells", energies)
            snap(650)
        rec.mark_solve_start()

    def on_solved(it, chunk, changed, tabu, phase):
        rec.on_solved(it, chunk, changed, tabu, phase)
        if write_gif:
            render(fw, ax_map, ax_hud, {"phase": "solved", "chunk": chunk, "changed": changed,
                                        "tabu": tabu},
                   f"Chunk {it} ({phase}): solved → {len(changed)} decisions changed", energies)
            snap(850)

    explore(fw, energies, on_load, on_solved)

    if write_gif:
        render(fw, ax_map, ax_hud, {}, "Final plan", energies)
        snap(3500)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=durations,
                       loop=0, optimize=True)
        print(f"{len(energies) - 1} chunks, {len(frames)} frames -> {out_path}")

    spent = fw.cost @ fw.x
    print(f"final H = {energies[-1]:.4f}; budget used {spent / fw.B:.1%}; "
          f"protected by us: {int(fw.x.sum())} cells; visible {len(fw.visible)}/{fw.n}")
    print({h: f"{v:.0%}" for h, v in fw.coverage().items()})

    if args.export:
        reference = load_reference(fw.free)
        payload = build_payload(fw, rec, args.solver, args.seed, args.instance.name, reference)
        args.export.parent.mkdir(parents=True, exist_ok=True)
        args.export.write_text(json.dumps(payload, indent=2))
        last = rec.steps[-1]
        gap = (last["H"] - reference["H_star"]) / abs(reference["H_star"]) * 100
        print(f"exported {len(rec.steps)} steps -> {args.export}")
        print(f"export final H = {last['H']:.4f}; gap to optimum {gap:.2f}%; "
              f"budget {last['budget_spent'] / fw.B:.1%}")
        print({h: f"{last['coverage'][h]['pct']:.1%}" for h in HABS})


if __name__ == "__main__":
    main()
