"""
Step-by-step figure of the Fog-of-War explorer + BF-DCQO.

Everything is computed on a small SYNTHETIC instance so the picture is
internally consistent (impacts, growth order, chunk decision):

  Step 1  impact of flipping each VISIBLE cell, Delta_i = H(x with x_i flipped) - H(x)
          (local: cell + 6 neighbours + HUD); cells in the fog are not computed
  Step 2  seed + priority-first growth (priority = -Delta_i); fog is revealed as the chunk grows
  Step 3  the chunk is solved (exact solve here, standing in for BF-DCQO)
  Step 4  impacts are recomputed, the solved chunk becomes tabu, next seed

Usage: python figures/explorer_steps.py -> figures/explorer_steps.png / .pdf
"""
import heapq
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, RegularPolygon

OUT = Path(__file__).parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
INK, MUTED = "#1F2328", "#5B6169"
PROT, ON, OFF = "#2E6B3A", "#7CC47F", "#EDE4CF"
CHUNK_EDGE = "#1B5FA8"
FOG = "#C3C7CD"
CMAP = plt.get_cmap("RdYlBu")
CHUNK_SIZE = 12

# ------------------------------------------------------------------ synthetic instance
COLS, ROWS = 11, 8
cells = [(c, r) for r in range(ROWS) for c in range(COLS)]
idx = {cell: k for k, cell in enumerate(cells)}
N = len(cells)


def cube(c, r):
    return c - (r - (r & 1)) // 2, r


def hexdist(a, b):
    q1, r1 = cube(*a)
    q2, r2 = cube(*b)
    return (abs(q1 - q2) + abs(r1 - r2) + abs(q1 + r1 - q2 - r2)) // 2


def xy(c, r):
    return np.sqrt(3) * (c + 0.5 * (r & 1)), 1.5 * r


nbrs = {k: [idx[o] for o in cells if hexdist(cells[k], o) == 1] for k in range(N)}
edges = [(i, j) for i in range(N) for j in nbrs[i] if i < j]

rng = np.random.default_rng(3)
P = np.array([xy(*c) for c in cells])


def smooth_field(n_bumps, scale):
    f = np.zeros(N)
    for _ in range(n_bumps):
        cx, cy = rng.uniform(P.min(0), P.max(0))
        f += np.exp(-((P[:, 0] - cx) ** 2 + (P[:, 1] - cy) ** 2) / (2 * scale ** 2))
    return f / f.max()


habit = np.stack([smooth_field(3, 3.5), smooth_field(2, 2.5), smooth_field(2, 2.0)], axis=1)
habit = 0.15 + habit                                         # every cell has a bit of each
cost = 0.6 + 0.9 * smooth_field(3, 3.0) + 0.1 * rng.random(N)
protected = np.zeros(N, bool)
for k, cell in enumerate(cells):
    if hexdist(cell, (1, 6)) <= 1 or hexdist(cell, (9, 1)) <= 1:
        protected[k] = True
free = ~protected
D = 0.30 * habit.sum(0) - habit[protected].sum(0)            # remaining deficits
BETA, LAM = 0.03, 0.06


def H(x):
    xx = x | protected
    cov = ((1 - habit[free].T @ x[free] / D) ** 2).sum()
    conn = -BETA * sum(xx[i] and xx[j] for i, j in edges)
    budget = LAM * cost[free] @ x[free]
    return cov + conn + budget


def impacts(x, visible):
    """Delta_i only for VISIBLE free cells (fog cells stay unknown = NaN).
    Equivalent to the local formula: cell data + its neighbours + HUD scalars."""
    e0 = H(x)
    d = np.full(N, np.nan)
    for i in visible:
        if free[i]:
            y = x.copy()
            y[i] = ~y[i]
            d[i] = H(y) - e0
    return d


def grow_chunk(x, visible, delta, tabu):
    """Priority-first growth. Neighbours hidden in the fog are revealed
    (and their Delta computed) only when the chunk reaches them."""
    visible, delta = set(visible), delta.copy()
    cand = [i for i in visible if free[i] and i not in tabu]
    seed = min(cand, key=lambda i: delta[i])
    revealed = set()

    def reveal(n):
        if n not in visible:
            visible.add(n)
            revealed.add(n)
            if free[n]:
                y = x.copy()
                y[n] = ~y[n]
                delta[n] = H(y) - H(x)

    order, seen, heap = [seed], {seed}, []
    for n in nbrs[seed]:
        reveal(n)
        if free[n] and n not in tabu:
            heapq.heappush(heap, (delta[n], n))
            seen.add(n)
    while heap and len(order) < CHUNK_SIZE:
        _, u = heapq.heappop(heap)
        order.append(u)
        for n in nbrs[u]:
            reveal(n)
            if free[n] and n not in tabu and n not in seen:
                heapq.heappush(heap, (delta[n], n))
                seen.add(n)
    frontier = {n for u in order for n in nbrs[u] if free[n] and n not in order}
    return seed, order, frontier, visible, delta, revealed


def solve_chunk(x, chunk):
    best, best_x = np.inf, x
    for bits in itertools.product([False, True], repeat=len(chunk)):
        y = x.copy()
        y[chunk] = bits
        e = H(y)
        if e < best:
            best, best_x = e, y
    return best_x


# initial plan: protect cheap cells next to existing reserves (a plausible but imperfect start)
x0 = np.zeros(N, bool)
for k in np.where(free)[0]:
    if any(protected[n] for n in nbrs[k]) and cost[k] < 1.2:
        x0[k] = True

# what is visible at the start: reserves and cells up to VIEW hexes away from them
VIEW = 2
prot_cells = [cells[k] for k in np.where(protected)[0]]
visible0 = {k for k in range(N) if min(hexdist(cells[k], c) for c in prot_cells) <= VIEW}

delta0 = impacts(x0, visible0)
seed, order, frontier, visible_g, delta_g, revealed = grow_chunk(x0, visible0, delta0, set())
x1 = solve_chunk(x0, order)
delta1 = impacts(x1, visible_g)
cand2 = [i for i in visible_g if free[i] and i not in order]
seed2 = min(cand2, key=lambda i: delta1[i])
changed = [i for i in order if x1[i] != x0[i]]
E0, E1 = H(x0), H(x1)

lim = np.nanmax(np.abs(np.concatenate([delta0, delta1])))
norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)


# ------------------------------------------------------------------ drawing helpers
def hexagon(ax, k, face, edge="white", lw=1.0, hatch=None, alpha=1.0, z=1):
    ax.add_patch(RegularPolygon(P[k], 6, radius=0.97, orientation=0, facecolor=face,
                                edgecolor=edge, linewidth=lw, hatch=hatch, alpha=alpha,
                                zorder=z))


def plan_dot(ax, k, x):
    if free[k] and x[k]:
        ax.plot(*P[k], "o", ms=5.5, color=INK, zorder=5)


def frame(ax, title, caption):
    ax.set_xlim(P[:, 0].min() - 1.2, P[:, 0].max() + 1.2)
    ax.set_ylim(P[:, 1].min() - 1.2, P[:, 1].max() + 1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=INK)
    ax.text(0.0, -0.035, caption, transform=ax.transAxes, va="top", ha="left",
            fontsize=9.6, color=MUTED, linespacing=1.4)


def fog(ax, k):
    hexagon(ax, k, FOG, hatch="////", alpha=0.85)


def delta_map(ax, delta, x, alpha=1.0):
    for k in range(N):
        if protected[k]:
            hexagon(ax, k, PROT)
        elif np.isnan(delta[k]):
            fog(ax, k)
            continue
        else:
            hexagon(ax, k, CMAP(norm(delta[k])), alpha=alpha)
        plan_dot(ax, k, x)


def star(ax, k, color=INK):
    ax.plot(*P[k], marker="*", ms=19, color=color, markeredgecolor="white",
            markeredgewidth=1.2, zorder=7)


# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(17, 13.6))
gs = fig.add_gridspec(2, 2, left=0.03, right=0.97, top=0.905, bottom=0.255,
                      wspace=0.08, hspace=0.27)
axs = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
fig.suptitle("How the explorer guides and BF-DCQO decides",
             fontsize=17, fontweight="bold", color=INK, y=0.975)
fig.text(0.5, 0.935, "The explorer never chooses what to protect: it only chooses where the "
         "quantum solver should look.", ha="center", fontsize=11.5, color=MUTED)

# ---- Step 1
ax = axs[0]
delta_map(ax, delta0, x0)
k_bad = int(np.nanargmin(delta0))
k_good = int(np.nanargmax(delta0))
k_doubt = int(np.nanargmin(np.where(free, np.abs(delta0), np.inf)))
for k, txt, dx, dy in [(k_bad, "flipping it helps a lot", -2.6, 3.4),
                       (k_doubt, "most doubtful (smallest |Δ|)", 3.6, -1.0),
                       (k_good, "well decided", -5.2, 0.4)]:
    ax.annotate(f"{txt}\nΔ = {delta0[k]:+.2f}", xy=P[k], xytext=P[k] + [dx, dy],
                fontsize=8.8, ha="center", color=INK, zorder=8,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=MUTED, lw=0.8),
                arrowprops=dict(arrowstyle="-", color=INK, lw=1))
frame(ax, "1 · Measure the impact of the visible cells",
      r"Only cells near the reserves are visible.  $\Delta_i = H(x\ \mathrm{with}\ x_i\ \mathrm{flipped}) - H(x)$ is local:" "\n"
      "it needs the cell, its 6 neighbours and the HUD.  Fog is not computed.  ● = protected in the current plan."),

# ---- Step 2
ax = axs[1]
delta_map(ax, delta_g, x0, alpha=0.30)
for k in revealed:
    if k not in order:
        ax.add_patch(RegularPolygon(P[k], 6, radius=0.80, orientation=0, fill=False,
                                    edgecolor="#7B3FA0", linewidth=1.6, linestyle="--", zorder=5))
for k in frontier:
    hexagon(ax, k, "none", edge=CHUNK_EDGE, lw=1.2, z=3)
for n, k in enumerate(order, 1):
    hexagon(ax, k, CMAP(norm(delta_g[k])), edge=CHUNK_EDGE, lw=2.2, z=4)
    if k in revealed:
        ax.add_patch(RegularPolygon(P[k], 6, radius=0.80, orientation=0, fill=False,
                                    edgecolor="#7B3FA0", linewidth=1.6, linestyle="--", zorder=5))
    plan_dot(ax, k, x0)
    ax.text(*(P[k] + [0, -0.45]), str(n), ha="center", va="center", fontsize=9,
            fontweight="bold", color=INK, zorder=6)
star(ax, seed)
frame(ax, "2 · Seed and grow the chunk (priority-first)",
      "★ seed = most negative visible Δ.  The chunk grows through neighbours, always adding the frontier\n"
      f"cell with the lowest Δ (numbers = order of entry) up to {CHUNK_SIZE} qubits.  Dashed purple = revealed from the fog.")

# ---- Step 3
ax = axs[2]
for k in range(N):
    if protected[k]:
        hexagon(ax, k, PROT, alpha=0.35)
    elif k in order:
        hexagon(ax, k, ON if x1[k] else OFF, edge=CHUNK_EDGE, lw=2.2, z=4)
    elif k in visible_g:
        hexagon(ax, k, "#D9DCE0", alpha=0.6)
        plan_dot(ax, k, x0)
    else:
        fog(ax, k)
for k in changed:
    ax.add_patch(RegularPolygon(P[k], 6, radius=0.80, orientation=0, fill=False,
                                edgecolor="#C0392B", linewidth=2.4, zorder=6))
cx, cy = P[order].mean(0)
ax.text(P[:, 0].max() + 0.6, P[:, 1].max() + 0.6,
        "inside BF-DCQO:\nDCQO circuit → sample → update bias\n"
        r"initial bias $h^b_i$ = current plan",
        ha="right", va="top", fontsize=9, color=CHUNK_EDGE, zorder=8,
        bbox=dict(boxstyle="round,pad=0.4", fc="#E4EFFB", ec=CHUNK_EDGE, lw=1.2))
frame(ax, "3 · BF-DCQO decides inside the chunk",
      "Green = protect, beige = do not protect.  Red outline = decision changed vs. the previous plan.\n"
      f"Outside cells are fixed and enter as local fields.  Energy: {E0:.3f} → {E1:.3f}.")

# ---- Step 4
ax = axs[3]
delta_map(ax, delta1, x1)
for k in order:
    hexagon(ax, k, "none", edge=INK, lw=0.6, hatch="////", z=3)
star(ax, seed2)
ax.annotate("tabu for a while", xy=P[order].mean(0), xytext=P[order].mean(0) + [-3.2, 3.6],
            fontsize=9, ha="center", color=INK, zorder=8,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=MUTED, lw=0.8),
            arrowprops=dict(arrowstyle="-", color=INK, lw=1))
frame(ax, "4 · Recompute impacts and pick the next seed",
      "The plan and the HUD changed, so Δ is recomputed for every visible cell.  The solved chunk is tabu\n"
      "(hatched); ★ = next seed among visible cells.  Repeat until no move improves or the budget is used.")

# ---- colourbar + legend
cax = fig.add_axes([0.30, 0.150, 0.40, 0.014])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation="horizontal")
cb.set_ticks([-lim, 0, lim])
cb.set_ticklabels(["Δ < 0\nflipping improves the plan\n(goes into a chunk first)",
                   "Δ ≈ 0\ndoubtful decision",
                   "Δ > 0\nwell decided\n(no qubit spent here)"])
cb.ax.tick_params(labelsize=9.2, length=0)
cb.outline.set_visible(False)

fig.legend(handles=[Patch(facecolor=PROT, label="already protected"),
                    Patch(facecolor="none", edgecolor=CHUNK_EDGE, linewidth=2, label="chunk (qubits)"),
                    Patch(facecolor=ON, label="BF-DCQO: protect"),
                    Patch(facecolor=OFF, label="BF-DCQO: do not protect"),
                    Patch(facecolor=FOG, hatch="////", edgecolor="white", label="fog (not loaded)"),
                    Patch(facecolor="none", edgecolor="#7B3FA0", linestyle="--", linewidth=1.6,
                          label="revealed while growing")],
           loc="lower center", bbox_to_anchor=(0.5, 0.172), ncol=6, frameon=False, fontsize=9.6)

# ---- bottom banner: who does what
y0, h = 0.030, 0.040
for x0_, w, txt, fc, ec in [
    (0.06, 0.40, "EXPLORER (classical) — guides: chooses WHERE to look", "#F3F1EC", "#8A8577"),
    (0.54, 0.40, "BF-DCQO (quantum) — decides: chooses WHAT to protect", "#E4EFFB", CHUNK_EDGE),
]:
    fig.patches.append(FancyBboxPatch((x0_, y0), w, h, boxstyle="round,pad=0.004,rounding_size=0.01",
                                      transform=fig.transFigure, fc=fc, ec=ec, lw=1.4))
    fig.text(x0_ + w / 2, y0 + h / 2, txt, ha="center", va="center", fontsize=11,
             fontweight="bold", color=INK)
fig.patches.append(FancyArrowPatch((0.465, y0 + h / 2), (0.535, y0 + h / 2),
                                   transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=18, lw=2, color=INK))

fig.text(0.5, 0.008, "Synthetic illustrative instance (not the challenge data); "
         "step 3 uses an exact solve in place of BF-DCQO.", ha="center", fontsize=8.5, color=MUTED)

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"explorer_steps.{ext}", dpi=200, bbox_inches="tight")
print(f"seed={cells[seed]} chunk={len(order)} changed={len(changed)} E: {E0:.3f}->{E1:.3f}")
