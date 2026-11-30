"""
Methodology figure for Fog-of-War BF-DCQO (Rio Quantum Hack 2026, Challenge 4).

Left : schematic hex map showing the cell states during exploration.
Right: the algorithm loop, with the BF-DCQO inner loop.

Usage: python figures/methodology.py   ->  figures/methodology.png / .pdf
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, RegularPolygon

OUT = Path(__file__).parent

# ---------------------------------------------------------------- palette
C = {
    "protected": "#2E6B3A",
    "frozen_on": "#7CC47F",
    "frozen_off": "#EDE4CF",
    "chunk": "#3E8EDE",
    "frontier": "#CFE3F7",
    "fog": "#C3C7CD",
    "classical_box": "#F3F1EC",
    "classical_edge": "#8A8577",
    "quantum_box": "#E4EFFB",
    "quantum_edge": "#3E8EDE",
    "text": "#1F2328",
    "muted": "#5B6169",
}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


# ---------------------------------------------------------------- hex grid helpers
def cube(col, row):
    q = col - (row - (row & 1)) // 2
    return q, row


def hex_dist(a, b):
    q1, r1 = cube(*a)
    q2, r2 = cube(*b)
    return (abs(q1 - q2) + abs(r1 - r2) + abs(q1 + r1 - q2 - r2)) // 2


def centre(col, row, r=1.0):
    return np.sqrt(3) * r * (col + 0.5 * (row & 1)), 1.5 * r * row


# ---------------------------------------------------------------- left panel
def draw_map(ax):
    cols, rows = 13, 10
    cells = [(c, r) for r in range(rows) for c in range(cols)]
    rng = np.random.default_rng(7)

    protected_seeds = [(1, 6), (2, 1)]
    explored_centre = (3, 4)
    chunk_centre = (7, 5)

    state = {}
    for cell in cells:
        if any(hex_dist(cell, s) <= 1 for s in protected_seeds):
            state[cell] = "protected"
        elif hex_dist(cell, chunk_centre) <= 2:
            state[cell] = "chunk"
        elif hex_dist(cell, explored_centre) <= 2 or (
            hex_dist(cell, (2, 1)) == 2 and cell[0] <= 4
        ):
            state[cell] = "frozen_on" if rng.random() < 0.5 else "frozen_off"
        elif hex_dist(cell, chunk_centre) == 3:
            state[cell] = "frontier"
        else:
            state[cell] = "fog"

    for cell, s in state.items():
        x, y = centre(*cell)
        poly = RegularPolygon(
            (x, y), 6, radius=0.97, orientation=0,
            facecolor=C[s], edgecolor="white", linewidth=1.2,
            hatch="////" if s == "fog" else None, zorder=1,
        )
        if s == "fog":
            poly.set_alpha(0.85)
        ax.add_patch(poly)
        if s == "chunk":
            ax.text(x, y, "q", ha="center", va="center", color="white",
                    fontsize=8, fontweight="bold", zorder=3)

    # outline of the active chunk
    for cell, s in state.items():
        if s == "chunk":
            x, y = centre(*cell)
            ax.add_patch(RegularPolygon((x, y), 6, radius=0.97, orientation=0,
                                        fill=False, edgecolor="#1B5FA8",
                                        linewidth=1.6, zorder=2))

    # exploration arrow: from explored area to the new chunk
    x0, y0 = centre(*explored_centre)
    x1, y1 = centre(*chunk_centre)
    ax.add_patch(FancyArrowPatch(
        (x0 + 1.2, y0 + 0.5), (x1 - 4.3, y1 - 0.3),
        arrowstyle="-|>", mutation_scale=18, linewidth=2.2,
        color=C["text"], connectionstyle="arc3,rad=-0.25", zorder=4))
    ax.text((x0 + x1) / 2 - 1.0, (y0 + y1) / 2 + 1.5, "discover",
            ha="center", fontsize=10, fontstyle="italic", color=C["text"], zorder=4)

    # chunk label
    ax.annotate("active chunk\n≤ 20 cells = qubits",
                xy=(x1 + 3.1, y1 + 2.6), xytext=(x1 + 4.4, y1 + 5.4),
                ha="center", fontsize=9.5, color="#1B5FA8", fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#1B5FA8", lw=1.2), zorder=4)

    # HUD box
    hud = ("HUD (global state)\n"
           r"$B^{\mathrm{rest}}$  remaining budget" "\n"
           r"$D_h^{\mathrm{rest}}$  remaining habitat deficits")
    ax.text(0.02, 0.98, hud, transform=ax.transAxes, va="top", ha="left",
            fontsize=9, color=C["text"], zorder=5,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                      edgecolor=C["muted"], linewidth=1))

    legend = [
        Patch(facecolor=C["protected"], label="already protected (spawn)"),
        Patch(facecolor=C["frozen_on"], label="frozen: protected by us"),
        Patch(facecolor=C["frozen_off"], label="frozen: not protected"),
        Patch(facecolor=C["chunk"], edgecolor="#1B5FA8", label="active chunk (qubits)"),
        Patch(facecolor=C["frontier"], label="visible frontier"),
        Patch(facecolor=C["fog"], hatch="////", edgecolor="white", label="fog (not loaded)"),
    ]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.02),
              ncol=3, frameon=False, fontsize=8.8, handlelength=1.6)

    xs = [centre(*c)[0] for c in cells]
    ys = [centre(*c)[1] for c in cells]
    ax.set_xlim(min(xs) - 1.2, max(xs) + 1.2)
    ax.set_ylim(min(ys) - 1.2, max(ys) + 1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) The map is loaded chunk by chunk", loc="left",
                 fontsize=12, fontweight="bold", color=C["text"])


# ---------------------------------------------------------------- right panel
def box(ax, x, y, w, h, title, body, kind):
    face = C[f"{kind}_box"]
    edge = C[f"{kind}_edge"]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.012,rounding_size=0.02",
                                facecolor=face, edgecolor=edge, linewidth=1.4))
    ax.text(x, y + h / 2 - 0.016, title, ha="center", va="top",
            fontsize=10.5, fontweight="bold", color=C["text"])
    if body:
        ax.text(x, y + h / 2 - 0.045, body, ha="center", va="top",
                fontsize=8.8, color=C["muted"], linespacing=1.35)


def arrow(ax, p, q, rad=0.0, color=None, lw=1.6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13,
                                 linewidth=lw, color=color or C["text"],
                                 connectionstyle=f"arc3,rad={rad}"))


def draw_flow(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(b) Fog-of-War BF-DCQO loop", loc="left",
                 fontsize=12, fontweight="bold", color=C["text"])

    X, W = 0.38, 0.62
    steps = [
        (0.925, 0.090, "1. Spawn",
         "existing protected areas + initial plan\n(LP-relaxation rounding)", "classical"),
        (0.795, 0.090, "2. Discover",
         r"seed at uncertain cells ($|\langle Z_i\rangle|\approx 0$, fractional LP)" "\n"
         "grow by energy-impact priority-first search, tabu",
         "classical"),
        (0.680, 0.068, "3. Load chunk", "≤ 20 connected cells → qubits", "classical"),
        (0.565, 0.090, "4. Build chunk Hamiltonian",
         r"$H = H_{\mathrm{cov}} + H_{\mathrm{conn}} + H_{\mathrm{budget}}$, conditioned on HUD"
         "\nand frozen neighbours (outside cells → local fields)",
         "classical"),
    ]
    for y, h, t, b, k in steps:
        box(ax, X, y, W, h, t, b, k)
    for (y1, h1, *_), (y2, h2, *_) in zip(steps, steps[1:]):
        arrow(ax, (X, y1 - h1 / 2), (X, y2 + h2 / 2))

    # ---- BF-DCQO inner loop (quantum)
    qy, qh = 0.335, 0.29
    ax.add_patch(FancyBboxPatch((X - W / 2, qy - qh / 2), W, qh,
                                boxstyle="round,pad=0.012,rounding_size=0.02",
                                facecolor=C["quantum_box"], edgecolor=C["quantum_edge"],
                                linewidth=1.8))
    ax.text(X, qy + qh / 2 - 0.02, "5. Solve chunk with BF-DCQO", ha="center",
            va="top", fontsize=10.5, fontweight="bold", color=C["text"])
    ax.text(X, qy + qh / 2 - 0.056,
            r"initial bias $h^b_i$ from the current plan · no classical parameter optimizer",
            ha="center", va="top", fontsize=8.6, color=C["muted"])
    arrow(ax, (X, steps[-1][0] - steps[-1][1] / 2), (X, qy + qh / 2))

    inner = [
        (X - 0.19, qy - 0.02, "DCQO circuit", "adiabatic + CD terms\n(Trotterized, Ket)"),
        (X + 0.19, qy - 0.02, "Sample", "shots → best\nfeasible samples"),
        (X, qy - 0.105, "Update bias", r"$h^b_i \leftarrow \langle Z_i\rangle$ (CVaR)"),
    ]
    for x, y, t, b in inner:
        ax.add_patch(FancyBboxPatch((x - 0.105, y - 0.032), 0.21, 0.064,
                                    boxstyle="round,pad=0.006,rounding_size=0.015",
                                    facecolor="white", edgecolor=C["quantum_edge"],
                                    linewidth=1.1))
        ax.text(x, y + 0.017, t, ha="center", va="center", fontsize=9,
                fontweight="bold", color=C["text"])
        ax.text(x, y - 0.010, b, ha="center", va="center", fontsize=7.6,
                color=C["muted"], linespacing=1.2)
    qc = C["quantum_edge"]
    arrow(ax, (inner[0][0] + 0.105, inner[0][1]), (inner[1][0] - 0.105, inner[1][1]), color=qc, lw=1.3)
    arrow(ax, (inner[1][0], inner[1][1] - 0.032), (inner[2][0] + 0.105, inner[2][1]), rad=-0.3, color=qc, lw=1.3)
    arrow(ax, (inner[2][0] - 0.105, inner[2][1]), (inner[0][0], inner[0][1] - 0.032), rad=-0.3, color=qc, lw=1.3)

    # ---- accept / freeze
    ay, ah = 0.105, 0.090
    box(ax, X, ay, W, ah, "6. Accept & freeze",
        "keep the sample if the global objective improves\n"
        "freeze chunk interior, keep border open, update HUD", "classical")
    arrow(ax, (X, qy - qh / 2), (X, ay + ah / 2))

    # ---- outer loop arrow back to Discover
    right = X + W / 2
    xr = right + 0.045
    y_disc = steps[1][0]
    ax.plot([right + 0.012, xr, xr], [ay, ay, y_disc], color=C["text"], lw=1.8,
            solid_capstyle="round")
    arrow(ax, (xr, y_disc), (right + 0.012, y_disc), lw=1.8)
    ax.text(xr + 0.025, (ay + y_disc) / 2, "repeat until no improvement or budget used",
            ha="center", va="center", fontsize=8.8, color=C["text"], rotation=90)

    legend = [
        Patch(facecolor=C["classical_box"], edgecolor=C["classical_edge"], label="classical"),
        Patch(facecolor=C["quantum_box"], edgecolor=C["quantum_edge"], label="quantum"),
    ]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.38, 0.045),
              ncol=2, frameon=False, fontsize=9)


# ---------------------------------------------------------------- main
def main():
    fig = plt.figure(figsize=(16, 8.6))
    ax_map = fig.add_axes([0.02, 0.12, 0.47, 0.79])
    ax_map.set_anchor("N")
    ax_flow = fig.add_axes([0.53, 0.04, 0.45, 0.87])
    draw_map(ax_map)
    draw_flow(ax_flow)
    fig.suptitle("Fog-of-War BF-DCQO: explore the map in chunks, solve each chunk with BF-DCQO",
                 fontsize=14, fontweight="bold", color=C["text"], y=0.985)
    fig.text(0.02, 0.012, "Schematic map (illustrative, not the challenge data).",
             fontsize=8.5, color=C["muted"])
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"methodology.{ext}", dpi=200, bbox_inches="tight")
    print("Saved figures/methodology.png and .pdf")


if __name__ == "__main__":
    main()
