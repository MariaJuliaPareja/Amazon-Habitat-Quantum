"""Figures of the final comparison: SA, QA, QAOA, BF-DCQO (2 Dec 2026).

Reads results/final/*.csv (scripts/final_tables.py, sa_dwave.py, fow_bfdcqo.py, backend_qaoa.py)
and results/olp_timing.csv. Writes figures/final/*.png:
  f1_pershot.png    P(optimum) and P(within budget) per sample, four methods x three instances
  f2_large_map.png  200-cell map: gap of the final plan to the certified optimum, one dot per run
  f3_duality.png    medium: every plan's H against budget share; why a price on cost misleads
  f4_backends.png   BF-DCQO time per state on Ket, Qiskit Aer, myQLM; QAOA per evaluation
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
from matplotlib.patches import FancyBboxPatch, RegularPolygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from unified_score import Tier  # noqa: E402

FIN, OUT = ROOT / "results/final", ROOT / "figures/final"
# Style of overview/viewer.html: warm paper, cards with a thin rounded border, Okabe-Ito colours
# with dark outlines, Segoe UI.
COL = {"SA": "#0072B2", "QA": "#CC79A7", "QAOA": "#009E73", "BF-DCQO": "#E69F00"}
INK, MUTED, GRID, REF = "#1F2328", "#5B6169", "#E3DED4", "#8A8F96"
CARD, LINE, PAPER = "#FFFCF8", "#E3DED4", "#F4F1EA"
MAP = {"protected": "#1E4D32", "free": "#F4F0E6", "free_edge": "#D9D3C7", "other": "#C5C8CE"}
METHODS = ("SA", "QA", "QAOA", "BF-DCQO")
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 7.5,
                     "text.color": INK, "axes.edgecolor": LINE, "axes.labelcolor": MUTED,
                     "axes.facecolor": CARD, "figure.facecolor": CARD,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
                     "axes.titlesize": 8.5, "axes.titlelocation": "left", "axes.titlepad": 5,
                     "axes.titlecolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.labelcolor": INK})


def _save(fig, name):
    """Save as a viewer card: rounded border on the paper colour."""
    fig.patch.set_facecolor(PAPER)
    fig.patches.append(FancyBboxPatch((0.004, 0.006), 0.992, 0.988, transform=fig.transFigure,
                                      boxstyle="round,pad=0,rounding_size=0.018",
                                      facecolor=CARD, edgecolor=LINE, lw=1.2, zorder=-10))
    fig.savefig(OUT / name, dpi=200, facecolor=PAPER)


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def f0():
    """The QUBO every method samples, each term labelled with the challenge hint it encodes."""
    terms = [
        (r"$\sum_h \left(1 - \frac{\sum_i a_{ih}\,x_i}{D_h}\right)^2$", "#0072B2",
         "habitat term", "every habitat needs its share:\n0 when each target is met exactly"),
        (r"$-\ \beta \sum_{\langle i,j\rangle} x_i\,x_j$", "#009E73",
         "connectivity term", "fragments are weaker than blocks:\nrewards protected neighbours"),
        (r"$-\ \gamma \sum_i p_i\,x_i$", "#CC79A7",
         "reserve term", "attach to existing reserves:\nrewards cells next to reserves"),
        (r"$+\ \mu\,\frac{\sum_i c_i\,x_i}{B}$", "#E69F00",
         "budget term", "land has a price: the rule\ncost of the plan ≤ B, as energy"),
    ]
    with plt.rc_context({"mathtext.fontset": "cm"}):
        fig = plt.figure(figsize=(7.3, 1.9))
        r = fig.canvas.get_renderer()
        y_eq, y_lab = 0.78, 0.45
        t = fig.text(0.02, y_eq, r"$H_{\mathrm{QUBO}}(x)\ =\ $", fontsize=14, va="center",
                     color=INK)
        x = t.get_window_extent(r).transformed(fig.transFigure.inverted()).x1
        gap = 0.012
        for k, (tex, c, name, hint) in enumerate(terms):
            t = fig.text(x, y_eq, tex, fontsize=14, va="center", color=INK)
            bb = t.get_window_extent(r).transformed(fig.transFigure.inverted())
            xc = (bb.x0 + bb.x1) / 2
            xl = 0.02 + 0.245 * k + 0.11  # label centres spread evenly under the formula
            fig.add_artist(plt.Line2D([bb.x0 + 0.01, bb.x1 - 0.005], [bb.y0 - 0.02] * 2,
                                      color=c, lw=2, transform=fig.transFigure))
            fig.patches.append(FancyBboxPatch((xl - 0.105, y_lab - 0.25), 0.21, 0.31,
                                              transform=fig.transFigure,
                                              boxstyle="round,pad=0,rounding_size=0.02",
                                              facecolor=CARD, edgecolor=c, lw=1.2))
            fig.text(xl, y_lab, name, fontsize=8, fontweight="bold", color=INK, ha="center",
                     va="center")
            fig.text(xl, y_lab - 0.13, hint, fontsize=6.5, color=MUTED, ha="center",
                     va="center", linespacing=1.3)
            fig.add_artist(matplotlib.patches.FancyArrowPatch(
                (xc, bb.y0 - 0.03), (xl, y_lab + 0.065), transform=fig.transFigure,
                arrowstyle="-|>", mutation_scale=8, color=c, lw=1.2))
            x = bb.x1 + gap
        fig.text(0.02, 0.03, r"$x_i = 1$: protect cell $i$;  $a_{ih}$: hectares of habitat $h$ in "
                 r"cell $i$;  $D_h$: hectares still missing for habitat $h$;  $p_i$: protected "
                 r"neighbours of $i$;  $c_i$: cost of $i$;  $B$: budget." "\n"
                 r"Fog of War replaces the price by the unbalanced penalty "
                 r"$-\lambda_1 g + \lambda_2 g^2$, $g = (B - c \cdot x)/s$.  On large, $a_{ih}$ "
                 r"is capped at $D_h$.  Towns and mines are not variables.", fontsize=6.5,
                 color=MUTED, va="bottom", linespacing=1.4)
        _save(fig, "f0_hamiltonian.png")
        plt.close(fig)


def f1():
    s = pd.read_csv(FIN / "summary.csv")
    sim = s
    rnd = {"small": 2.0**-12, "medium": 2.0**-20, "large chunks": 2.0**-20}
    inst = ("small", "medium", "large chunks")
    names = ("small\n12 cells", "medium\n20 cells", "large: 20-cell\nsubproblems")
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 1.95), gridspec_kw=dict(width_ratios=[1.4, 1]))
    w = 0.19
    for col, ax, title in (("p_opt", axes[0], "P(sample is the optimal plan)"),
                           ("p_feas", axes[1], "P(sample is within budget)")):
        for j, m in enumerate(METHODS):
            for i, t in enumerate(inst):
                v = float(sim[(sim.family == m) & (sim.instance == t)][col].iloc[0])
                x = i + (j - 1.5) * w
                if col == "p_opt" and v == 0:
                    ax.plot(x, 1.4e-7, marker="x", color=COL[m], ms=5, mew=1.6)
                    ax.text(x, 2.6e-7, "0", ha="center", fontsize=6.5, color=INK)
                    continue
                base = 1e-7 if col == "p_opt" else 0
                ax.bar(x, v - base, w * 0.9, bottom=base, color=COL[m],
                       edgecolor=INK, lw=0.7)
        if col == "p_opt":
            ax.set_yscale("log")
            ax.set_ylim(1e-7, 0.1)
            for i, t in enumerate(inst):
                ax.hlines(rnd[t], i - 0.45, i + 0.45, color=REF, lw=1, ls="--")
        else:
            ax.set_ylim(0, 1.05)
        ax.set_xticks(range(3), names)
        ax.set_title(title)
        _grid(ax)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Patch(color=COL[m], label=m + (" (simulated)" if m == "QA" else ""))
               for m in METHODS]
    handles += [Line2D([], [], marker="x", ls="", color=INK, mew=2, label="0 samples optimal"),
                Line2D([], [], ls="--", color=REF, label="random guess")]
    fig.legend(handles=handles, ncol=6, frameon=False, fontsize=7, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), handlelength=1.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, "f1_pershot.png")
    plt.close(fig)


def f2():
    lm = pd.read_csv(FIN / "large_map.csv")
    fig, ax = plt.subplots(figsize=(6.3, 2.2))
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
        ax.scatter(g, y + np.asarray(jitter), s=30, color=COL[fam], edgecolor=INK, lw=0.8,
                   zorder=3)
        ax.vlines(med, y - 0.3, y + 0.3, color=INK, lw=1.5)
        ax.text(med + 0.15, y + 0.24, f"median {med:.1f} % ({len(g)} runs)", fontsize=7,
                color=INK, ha="left")
    fig.text(0.01, 0.01, "Not on this chart. QA and QAOA are simulated on a classical computer "
             "(no quantum hardware), and a 200-qubit state cannot be simulated.\nBoth are "
             "measured on the 20-cell subproblems of the large map instead (per-shot figure).",
             fontsize=6.5, color=MUTED, va="bottom")
    ax.axvline(0, color=REF, lw=1, ls="--")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-0.5, xmax)
    ax.set_xlabel("gap of the final plan to the certified optimum H* = -1.888 "
                  "(% of |H*|, lower is better)")
    ax.set_title("Large map, 200 cells: quality of the final plan (one dot per run)")
    _grid(ax, "x")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    _save(fig, "f2_large_map.png")
    plt.close(fig)


def f3():
    t = Tier("medium")
    e = t.enumerate()
    info = json.loads((FIN / "instances.json").read_text())["medium"]
    spend = e["X"] @ (t.cost / t.B)
    H = e["H"]
    rng = np.random.default_rng(0)
    pick = rng.choice(len(H), 60000, replace=False)
    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    ok = spend[pick] <= 1
    ax.scatter(spend[pick][ok], H[pick][ok], s=2, color="#B8B1A4", lw=0, rasterized=True,
               label="plans within budget (sample)")
    ax.scatter(spend[pick][~ok], H[pick][~ok], s=2, color="#E6E0D4", lw=0, rasterized=True,
               label="over budget")
    mu = info["mu_H_units"]
    xs = np.linspace(0.3, 1.6, 10)
    k = e["kmu"]
    ax.plot(xs, H[k] - mu * (xs - spend[k]), color=MUTED, lw=1, ls="--",
            label=f"price line, slope -mu ({mu:.2f})")
    opt = e["kstar"]
    sa = t.x_of([798, 799, 800, 801, 803])
    ax.plot(spend[opt], H[opt], "*", ms=11, color="#F2C14E", mec=INK, mew=0.8,
            label="optimal plan within budget")
    ax.plot(sa @ t.cost / t.B, t.H(sa)[0], "o", ms=6, color=COL["SA"], mec=INK, mew=0.8,
            label="where SA lands")
    ax.axvline(1, color=REF, lw=1)
    ax.text(1.01, -0.9, "budget", fontsize=6.5, color=MUTED)
    ax.set_xlim(0.3, 1.6)
    ax.set_ylim(-1.0, 3.6)
    ax.set_xlabel("cost / budget")
    ax.set_ylabel("H (lower is better)")
    ax.set_title("Medium: a price on cost\nfavours a cheaper plan")
    ax.legend(fontsize=6, frameon=True, facecolor=CARD, edgecolor=LINE, framealpha=0.95,
              loc="upper right", markerscale=1,
              handletextpad=0.3)
    for h in ax.get_legend().legend_handles[:2]:
        h.set_sizes([10])
    _grid(ax)
    fig.tight_layout()
    _save(fig, "f3_duality.png")
    plt.close(fig)


def f4():
    tm = pd.read_csv(ROOT / "results/olp_timing.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.3, 2.15))
    style = {"ket": ("Ket", "#0072B2", "o"), "qiskit": ("Qiskit Aer", "#D55E00", "s"),
             "qlm": ("myQLM", "#009E73", "^")}
    for b, (lab, c, mk) in style.items():
        d = tm[tm.backend == b].sort_values("n")
        ax.plot(d.n, d.seconds_median, marker=mk, color=c, lw=1.6, ms=4.5, mec=INK, mew=0.6,
                label=lab)
        ax.text(d.n.iloc[-1] + 0.3, d.seconds_median.iloc[-1], lab, fontsize=7, color=INK,
                va="center")
    ax.set_yscale("log")
    ax.set_xlim(11, 25)
    ax.set_xlabel("qubits")
    ax.set_ylabel("seconds per state")
    ax.set_title("BF-DCQO: one state (team server, 2 threads)")
    ax.text(24.7, ax.get_ylim()[0] * 1.3, f"states agree to fidelity >= "
            f"{tm.fidelity_vs_ket.min():.7f}", fontsize=6.5, color=MUTED, ha="right")
    _grid(ax)
    p = FIN / "backend_qaoa_eval.csv"
    if p.exists():
        q = pd.read_csv(p)
        q = q[q.what.str.startswith("one state")]
        paths = [("ket", "Ket", "#0072B2"),
                 ("quantum_info", "Qiskit reference simulator (toolkit before 2 Dec)", "#F2B28A"),
                 ("Aer", "Qiskit Aer (toolkit since 2 Dec)", "#D55E00")]
        w = 0.26
        for j, (key, lab, c) in enumerate(paths):
            d = q[q.backend.str.contains(key)].sort_values("n")
            xs = np.arange(len(d)) + (j - 1) * w
            bx.bar(xs, d.seconds_median, w * 0.9, color=c, edgecolor=INK, lw=0.7, label=lab)
            for x, v in zip(xs, d.seconds_median, strict=True):
                bx.text(x, v * 1.15, f"{v:.2g}", ha="center", fontsize=6.5, color=INK)
        bx.set_xticks(range(2), [f"{n} qubits" for n in sorted(q.n.unique())])
        bx.set_yscale("log")
        bx.set_ylim(0.01, 100)
        bx.set_ylabel("seconds per training evaluation")
        bx.set_title("QAOA p=3: one training evaluation (laptop)")
        bx.legend(fontsize=6.5, frameon=False, loc="upper left", handlelength=1.2)
        _grid(bx)
    fig.tight_layout()
    _save(fig, "f4_backends.png")
    plt.close(fig)


def f5():
    t = Tier("large")
    df = t.df
    lm = pd.read_csv(FIN / "large_map.csv")
    info = json.loads((FIN / "instances.json").read_text())["large"]
    plans = [("Best plan (MILP);\nSA, tuned penalty: same",
              info["opt_cells"], "#56B4E9", info["opt_H"])]
    bf = FIN / "large_map_bfdcqo.csv"
    if bf.exists():
        b = pd.read_csv(bf).sort_values("H").iloc[0]
        plans.append((f"BF-DCQO, Fog of War\n(best run, gap {b.gap_pct:.1f} %)",
                      [int(c) for c in str(b.cell_ids).split(";")], COL["BF-DCQO"], b.H))
    sa = pd.read_csv(FIN / "sa_whole_map.csv")
    sa = sa[sa.mu_rule.str.contains("config")].sort_values("H").iloc[0]
    plans.append((f"SA, price encoding\n(best of 3, gap {sa.gap_pct:.1f} %)",
                  [int(c) for c in str(sa.cells).split(";")], COL["SA"], sa.H))
    xy = df[["x_km", "y_km"]].to_numpy(float)
    nn = np.median([np.hypot(*(xy[i] - xy[j])) for i in range(0, len(xy), 7)
                    for j in range(len(xy)) if 0 < np.hypot(*(xy[i] - xy[j])) < 12])
    r = nn / np.sqrt(3) * 0.98
    fig, axes = plt.subplots(1, len(plans), figsize=(4.1, 1.75))
    for ax, (title, cells, c, _) in zip(axes, plans, strict=True):
        sel = set(cells)
        for cid, row in df.iterrows():
            fc = MAP["protected"] if row.status == "protected" else (
                c if cid in sel else MAP["free"])
            if row.status not in ("protected", "free"):
                fc = MAP["other"]
            ax.add_patch(RegularPolygon((row.x_km, row.y_km), 6, radius=r, orientation=0,
                                        facecolor=fc, edgecolor=MAP["free_edge"], lw=0.2))
        ax.set_xlim(xy[:, 0].min() - 2 * r, xy[:, 0].max() + 2 * r)
        ax.set_ylim(xy[:, 1].min() - 2 * r, xy[:, 1].max() + 2 * r)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=6.5)
    fig.text(0.02, 0.025, "dark green: existing reserves; coloured: protected by the plan;\n"
             "light: free cells left out; grey: towns and mines.", fontsize=5.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.2)
    _save(fig, "f5_maps.png")
    plt.close(fig)
    del lm


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (f0, f1, f2, f3, f4, f5):
        f()
        print("done", f.__name__, flush=True)


if __name__ == "__main__":
    main()
