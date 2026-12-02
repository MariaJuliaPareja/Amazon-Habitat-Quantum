"""Figures of the final comparison: SA, QA, QAOA, BF-DCQO (2 Dec 2026).

Reads results/final/*.csv (scripts/final_tables.py, sa_dwave.py, fow_bfdcqo.py, backend_qaoa.py,
qa_embedding.py) and results/olp_timing.csv. Writes figures/final/*.png:
  f1_pershot.png    P(optimum) and P(within budget) per sample, four methods x three instances
  f2_large_map.png  200-cell map: gap of the final plan to the certified optimum, one dot per run
  f3_duality.png    medium: every plan's H against budget share; why a price on cost misleads
  f4_backends.png   time per circuit vs qubits on Ket, Qiskit Aer, myQLM (+ QAOA Ket vs Qiskit)
  f5_maps.png       large map: certified optimum, best BF-DCQO plan, best SA plan
Colours: categorical slots 1-4 of the dataviz reference palette, one per method, fixed order.

usage: python -I figures/final_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import RegularPolygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from unified_score import Tier  # noqa: E402

FIN, OUT = ROOT / "results/final", ROOT / "figures/final"
COL = {"SA": "#257de0", "QA": "#f47230", "QAOA": "#00b894", "BF-DCQO": "#f2a600"}
INK, MUTED, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
METHODS = ("SA", "QA", "QAOA", "BF-DCQO")
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
                     "axes.titlesize": 10, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False})


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def f1():
    s = pd.read_csv(FIN / "summary.csv")
    sim = s[~s.variant.str.contains("QPU")]
    qpu = s[s.variant.str.contains("QPU")]
    rnd = {"small": 2.0**-12, "medium": 2.0**-20, "large chunks": 2.0**-20}
    inst = ("small", "medium", "large chunks")
    names = ("small\n12 cells", "medium\n20 cells", "large: 20-cell\nsubproblems")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw=dict(width_ratios=[1.4, 1]))
    w = 0.19
    for col, ax, title in (("p_opt", axes[0], "P(sample is the optimal plan)"),
                           ("p_feas", axes[1], "P(sample is within budget)")):
        for j, m in enumerate(METHODS):
            for i, t in enumerate(inst):
                v = float(sim[(sim.family == m) & (sim.instance == t)][col].iloc[0])
                x = i + (j - 1.5) * w
                if col == "p_opt" and v == 0:
                    ax.plot(x, 1.4e-7, marker="x", color=COL[m], ms=7, mew=2)
                    ax.text(x, 2.6e-7, "0", ha="center", fontsize=7.5, color=INK)
                    continue
                base = 1e-7 if col == "p_opt" else 0
                ax.bar(x, v - base, w * 0.9, bottom=base, color=COL[m],
                       edgecolor="white", lw=1)
        if col == "p_opt":
            ax.set_yscale("log")
            ax.set_ylim(1e-7, 0.1)
            for i, t in enumerate(inst):
                ax.hlines(rnd[t], i - 0.45, i + 0.45, color=REF, lw=1, ls="--")
            ax.text(2.47, rnd["large chunks"] * 1.6, "random\nguess", fontsize=7, color=MUTED,
                    ha="right", va="bottom")
        else:
            ax.set_ylim(0, 1.05)
            for i, t in enumerate(inst):
                d = qpu[qpu.instance == t]
                if len(d):
                    x = i + (1 - 1.5) * w
                    ax.plot(x, float(d.p_feas.iloc[0]), marker="D", ms=6, color=INK,
                            mfc="white", mew=1.5, zorder=5)
        ax.set_xticks(range(3), names)
        ax.set_title(title)
        _grid(ax)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Patch(color=COL[m], label=m + (" (simulated)" if m == "QA" else ""))
               for m in METHODS]
    handles += [Line2D([], [], marker="x", ls="", color=INK, mew=2, label="0 samples optimal"),
                Line2D([], [], marker="D", ls="", color=INK, mfc="white", mew=1.5,
                       label="QA on D-Wave QPU (P(optimal) = 0)"),
                Line2D([], [], ls="--", color=REF, label="random guess")]
    fig.legend(handles=handles, ncol=7, frameon=False, fontsize=7.5, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), handlelength=1.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "f1_pershot.png", dpi=200)
    plt.close(fig)


def f2():
    lm = pd.read_csv(FIN / "large_map.csv")
    fig, ax = plt.subplots(figsize=(10, 3.3))
    sa = lm[lm.family == "SA"]
    rows = [("SA, whole map: penalty tuned for 200 cells", "SA",
             sa[sa.variant.str.contains("tuned on the whole map")]),
            ("SA, whole map: price, MU by the config rule", "SA",
             sa[sa.variant.str.contains("config rule")]),
            ("SA, whole map: penalty tuned for 20-cell chunks", "SA",
             sa[sa.variant.str.contains("as BF-DCQO chunks")]),
            ("BF-DCQO, Fog of War (20-qubit chunks)", "BF-DCQO",
             lm[(lm.family == "BF-DCQO")])]
    xmax = 12.0
    for y, (_label, fam, d) in enumerate(rows):
        g = d.gap_pct.astype(float).to_numpy()
        if not len(g):
            continue
        med = float(np.median(g))
        if med > xmax:
            ax.annotate(f"all {len(g)} runs at {med:.1f} %", (xmax - 0.1, y), xytext=(-6, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=7.5,
                        color=COL[fam], arrowprops=dict(arrowstyle="->", color=COL[fam]))
            continue
        jitter = np.linspace(-0.15, 0.15, len(g)) if len(g) > 1 else [0]
        ax.scatter(g, y + np.asarray(jitter), s=40, color=COL[fam], edgecolor="white", lw=1.5,
                   zorder=3)
        ax.vlines(med, y - 0.3, y + 0.3, color=INK, lw=1.5)
        ax.text(med + 0.15, y + 0.2, f"median {med:.1f} % ({len(g)} runs)", fontsize=7.5,
                color=INK, ha="left")
    fig.text(0.01, 0.01, "Not on this chart. QA: the whole map needs a 200-qubit clique; it does "
             "not embed in Advantage (Pegasus P16), an ideal Zephyr Z15 graph holds it with "
             "2,800 qubits and chains of 14.\nQAOA: 200 qubits cannot be simulated. Both are "
             "measured on the 20-cell subproblems instead (per-shot figure).", fontsize=7.5,
             color=MUTED, va="bottom")
    ax.axvline(0, color=REF, lw=1, ls="--")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-0.5, xmax)
    ax.set_xlabel("gap of the final plan to the certified optimum H* = -1.888 "
                  "(% of |H*|, lower is better)")
    ax.set_title("Large map, 200 cells: quality of the final plan (one dot per run)")
    _grid(ax, "x")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "f2_large_map.png", dpi=200)
    plt.close(fig)


def f3():
    t = Tier("medium")
    e = t.enumerate()
    info = json.loads((FIN / "instances.json").read_text())["medium"]
    spend = e["X"] @ (t.cost / t.B)
    H = e["H"]
    rng = np.random.default_rng(0)
    pick = rng.choice(len(H), 60000, replace=False)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ok = spend[pick] <= 1
    ax.scatter(spend[pick][ok], H[pick][ok], s=2, color="#b9b9b9", lw=0, rasterized=True,
               label="plans within budget (sample)")
    ax.scatter(spend[pick][~ok], H[pick][~ok], s=2, color="#e3e3e3", lw=0, rasterized=True,
               label="over budget")
    mu = info["mu_H_units"]
    xs = np.linspace(0.3, 1.6, 10)
    k = e["kmu"]
    ax.plot(xs, H[k] - mu * (xs - spend[k]), color=MUTED, lw=1, ls="--",
            label=f"price line, slope -mu ({mu:.2f})")
    opt = e["kstar"]
    sa = t.x_of([798, 799, 800, 801, 803])
    ax.plot(spend[opt], H[opt], "*", ms=13, color=INK, label="optimal plan within budget")
    ax.plot(sa @ t.cost / t.B, t.H(sa)[0], "o", ms=8, color=COL["SA"], mec="white",
            label="where SA and the QPU land")
    ax.axvline(1, color=REF, lw=1)
    ax.text(1.01, -0.9, "budget", fontsize=7.5, color=MUTED)
    ax.set_xlim(0.3, 1.6)
    ax.set_ylim(-1.0, 3.6)
    ax.set_xlabel("cost / budget")
    ax.set_ylabel("H (lower is better)")
    ax.set_title("Medium: a price on cost favours a cheaper plan")
    ax.legend(fontsize=6.5, frameon=False, loc="upper right", markerscale=1)
    _grid(ax)
    fig.tight_layout()
    fig.savefig(OUT / "f3_duality.png", dpi=200)
    plt.close(fig)


def f4():
    tm = pd.read_csv(ROOT / "results/olp_timing.csv")
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    style = {"ket": ("Ket", "#257de0", "o"), "qiskit": ("Qiskit Aer", "#f47230", "s"),
             "qlm": ("myQLM", "#00b894", "^")}
    for b, (lab, c, mk) in style.items():
        d = tm[tm.backend == b].sort_values("n")
        ax.plot(d.n, d.seconds_median, marker=mk, color=c, lw=2, ms=6, label=f"{lab} (BF-DCQO)")
        ax.text(d.n.iloc[-1] + 0.3, d.seconds_median.iloc[-1], lab, fontsize=7.5, color=INK,
                va="center")
    p = FIN / "backend_qaoa.csv"
    if p.exists():
        q = pd.read_csv(p)
        for b, (lab, c, mk) in style.items():
            d = q[q.backend == b]
            if len(d):
                per = d.seconds / d.circuit_evals
                ax.scatter(d.n, per, marker=mk, s=50, facecolor="white", edgecolor=c, lw=1.5,
                           zorder=4, label=f"{lab} (QAOA p=3, per evaluation)")
    ax.set_yscale("log")
    ax.set_xlim(11, 24.5)
    ax.set_xlabel("qubits")
    ax.set_ylabel("seconds per circuit (state)")
    ax.set_title("Same circuit, three simulators")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    ax.text(24.3, ax.get_ylim()[0] * 1.3, "BF-DCQO states agree to fidelity >= 0.9999997",
            fontsize=7, color=MUTED, ha="right")
    _grid(ax)
    fig.tight_layout()
    fig.savefig(OUT / "f4_backends.png", dpi=200)
    plt.close(fig)


def f5():
    t = Tier("large")
    df = t.df
    lm = pd.read_csv(FIN / "large_map.csv")
    info = json.loads((FIN / "instances.json").read_text())["large"]
    plans = [("Certified optimum (MILP); SA with the\npenalty tuned for 200 cells finds it too",
              info["opt_cells"], INK, info["opt_H"])]
    bf = FIN / "large_map_bfdcqo.csv"
    if bf.exists():
        b = pd.read_csv(bf).sort_values("H").iloc[0]
        plans.append((f"BF-DCQO, Fog of War\n(best run with cells saved, gap {b.gap_pct:.1f} %)",
                      [int(c) for c in str(b.cell_ids).split(";")], COL["BF-DCQO"], b.H))
    sa = pd.read_csv(FIN / "sa_whole_map.csv")
    sa = sa[sa.mu_rule.str.contains("config")].sort_values("H").iloc[0]
    plans.append((f"SA, whole map, price encoding\n(best of 3 runs, gap {sa.gap_pct:.1f} %)",
                  [int(c) for c in str(sa.cells).split(";")], COL["SA"], sa.H))
    xy = df[["x_km", "y_km"]].to_numpy(float)
    nn = np.median([np.hypot(*(xy[i] - xy[j])) for i in range(0, len(xy), 7)
                    for j in range(len(xy)) if 0 < np.hypot(*(xy[i] - xy[j])) < 12])
    r = nn / np.sqrt(3) * 0.98
    fig, axes = plt.subplots(1, len(plans), figsize=(10, 3.3))
    for ax, (title, cells, c, _) in zip(axes, plans, strict=True):
        sel = set(cells)
        for cid, row in df.iterrows():
            fc = "#2e6b3a" if row.status == "protected" else (c if cid in sel else "#efefef")
            if row.status not in ("protected", "free"):
                fc = "#d0d0d0"
            ax.add_patch(RegularPolygon((row.x_km, row.y_km), 6, radius=r, orientation=0,
                                        facecolor=fc, edgecolor="white", lw=0.3))
        ax.set_xlim(xy[:, 0].min() - 2 * r, xy[:, 0].max() + 2 * r)
        ax.set_ylim(xy[:, 1].min() - 2 * r, xy[:, 1].max() + 2 * r)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=8.5)
    fig.text(0.01, 0.01, "dark green: existing reserves; coloured: cells the plan protects; "
             "light grey: free cells left out.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "f5_maps.png", dpi=200)
    plt.close(fig)
    del lm


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (f1, f2, f3, f4, f5):
        f()
        print("done", f.__name__, flush=True)


if __name__ == "__main__":
    main()
