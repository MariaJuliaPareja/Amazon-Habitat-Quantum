"""Energy landscape of the cost Hamiltonian, small and medium (every plan enumerated, 2026-12-01).

Left panels: H of every plan against the share of the budget it spends. The dashed line is the
budget price: the price MU makes the plan where that line first touches the cloud the lowest
state, which is not the best affordable plan (duality gap).
Right panels: H of every affordable plan against its distance from the optimum (number of cells
that differ). Circles are traps with the budget enforced: affordable plans that no affordable
one-cell change or swap (one cell in, one out) improves. Simulated annealing that uses these
moves can get stuck in them. The CSV also lists the traps for one-cell changes only.

H is the formula of src/config.py, lower is better (small and medium: beta = gamma = 0.10).

Outputs: figures/energy_landscape.png, results/landscape_local_minima.csv
usage: python -I figures/energy_landscape.py <conserv_parent> <data>
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import config as C  # noqa: E402

INK, MUTED, CLOUD = "#191919", "#666666", "#c4c4c4"
OPT, GROUND, LOCAL = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3


def landscape(b, Instance, data, tier):
    inst = Instance.load(f"{data}/amazon/{tier}")
    free = pd.read_csv(f"{data}/amazon/{tier}/cells.csv")
    ids = free[free.status == "free"].cell_id.to_numpy()
    assert np.allclose(free[free.status == "free"].cost, inst.c), "cell order differs"
    n = inst.N
    X = b.all_x(n)
    e0 = b.energies(b.model(inst, 0.0), X)
    H = 2 * e0 + int(((inst.T - inst.A) > 0).sum())  # the formula of src/config.py
    spend = X @ inst.c / inst.B
    feas = spend <= 1 + 1e-9
    k_opt = int(np.flatnonzero(feas)[np.argmin(H[feas])])
    mu_half = next(float(m) for m in C.geomspace(C.MU_GRID_SMALL_MEDIUM)
                   if feas[np.argmin(e0 + m * spend)])
    mu = 2 * mu_half
    k_gnd = int(np.argmin(H + mu * spend))
    # single-flip local minima with the budget enforced
    idx = np.arange(2**n)
    better = np.zeros(2**n, bool)
    for i in range(n):
        nb = idx ^ (1 << (n - 1 - i))
        better |= feas[nb] & (H[nb] < H - 1e-12)
    local = np.flatnonzero(feas & ~better)
    # with swaps too (one cell in, one out): the moves of the whole-map SA
    for i in range(n):
        for j in range(i + 1, n):
            nb = idx ^ ((1 << (n - 1 - i)) | (1 << (n - 1 - j)))
            better |= (X[:, i] != X[:, j]) & feas[nb] & (H[nb] < H - 1e-12)
    swap_local = np.flatnonzero(feas & ~better)
    dist = (X != X[k_opt]).sum(1)
    return dict(tier=tier, n=n, ids=ids, X=X, H=H, spend=spend, feas=feas, k_opt=k_opt,
                k_gnd=k_gnd, mu=mu, local=local, swap_local=swap_local, dist=dist)


def panel_budget(ax, L):
    H, sp = L["H"], L["spend"]
    big = len(H) > 10_000
    ax.scatter(100 * sp, H, s=1 if big else 6, color=CLOUD, alpha=0.08 if big else 0.6,
               lw=0, rasterized=True)
    ax.axvline(100, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(101, 0.97, "budget", transform=ax.get_xaxis_transform(), color=MUTED, fontsize=8,
            va="top")
    g, o = L["k_gnd"], L["k_opt"]
    level = H[g] + L["mu"] * sp[g]
    xs = np.linspace(0, 160, 50)
    ax.plot(xs, level - L["mu"] * xs / 100, color=GROUND, lw=1.5, ls=(0, (5, 3)))
    ax.scatter(100 * sp[g], H[g], s=70, marker="D", color=GROUND, ec="white", lw=1.5, zorder=5)
    ax.scatter(100 * sp[o], H[o], s=150, marker="*", color=OPT, ec="white", lw=1, zorder=6)
    ax.annotate(f"lowest state with the price\n(MU = {L['mu']:.2f}): {H[g]:.3f}",
                (100 * sp[g], H[g]), xytext=(-12, 26), textcoords="offset points",
                ha="right", fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.annotate(f"best affordable plan: {H[o]:.3f}", (100 * sp[o], H[o]), xytext=(10, -20),
                textcoords="offset points", fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlim(0, 160)
    ax.set_ylim(H.min() - 0.3, 4.6)
    ax.set_xlabel("budget used (%)", color=INK)
    ax.set_ylabel("H (lower is better)", color=INK)


def panel_distance(ax, L, rng):
    f = L["feas"]
    H, d = L["H"][f], L["dist"][f]
    big = f.sum() > 10_000
    ax.scatter(d + rng.uniform(-0.25, 0.25, d.size), H, s=1 if big else 6, color=CLOUD,
               alpha=0.3 if big else 0.6, lw=0, rasterized=True)
    loc = [k for k in L["swap_local"] if k != L["k_opt"]]
    n_flip = sum(k != L["k_opt"] for k in L["local"])
    ax.scatter(L["dist"][loc], L["H"][loc], s=190, facecolors="none", edgecolors=LOCAL, lw=2.2,
               zorder=7)
    o, g = L["k_opt"], L["k_gnd"]
    ax.scatter(0, L["H"][o], s=150, marker="*", color=OPT, ec="white", lw=1, zorder=6)
    ax.scatter(L["dist"][g], L["H"][g], s=70, marker="D", color=GROUND, ec="white", lw=1.5,
               zorder=6)
    first = min(loc, key=lambda k: L["H"][k]) if loc else o
    ax.annotate(f"{len(loc):,} trap{'s' if len(loc) != 1 else ''} with one-cell changes "
                "and swaps\n"
                f"({n_flip:,} with one-cell changes only)",
                (L["dist"][first], L["H"][first]), xytext=(18, 40), textcoords="offset points",
                fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.annotate("optimum", (0, L["H"][o]), xytext=(8, -16), textcoords="offset points",
                fontsize=8, color=INK)
    ax.set_xlim(-0.6, d.max() + 0.6)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_ylim(L["H"][o] - 0.3, 4.6)
    ax.set_xlabel("cells different from the optimum", color=INK)
    ax.set_ylabel("H of affordable plans", color=INK)


def main():
    conserv, data = sys.argv[1], sys.argv[2]
    sys.argv = [sys.argv[0], conserv, data, "unused"]  # the bench module reads sys.argv[1]
    sys.path.insert(0, conserv)
    import ch4_bfdcqo_bench as b
    from conserv import Instance

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9), dpi=150)
    rows = []
    for r, tier in enumerate(("small", "medium")):
        L = landscape(b, Instance, data, tier)
        panel_budget(axes[r, 0], L)
        panel_distance(axes[r, 1], L, rng)
        n_aff = int(L["feas"].sum())
        axes[r, 0].set_title(f"{tier.capitalize()} ({L['n']} cells, {2 ** L['n']:,} plans): "
                             "the price picks a cheaper plan", loc="left", fontsize=10.5,
                             color=INK, fontweight="bold")
        axes[r, 1].set_title(f"{tier.capitalize()}: {n_aff:,} affordable plans by distance "
                             "from the optimum", loc="left", fontsize=10.5, color=INK,
                             fontweight="bold")
        rows.extend(dict(size=tier, is_optimum=bool(k == L["k_opt"]),
                         H=round(float(L["H"][k]), 5),
                         cells_from_optimum=int(L["dist"][k]),
                         budget_used=round(float(L["spend"][k]), 4),
                         also_minimum_with_swaps=bool(k in set(L["swap_local"])),
                         cell_ids=";".join(map(str, L["ids"][L["X"][k] == 1])))
                    for k in L["local"])
        sw = [k for k in L["swap_local"] if k != L["k_opt"]]
        print(f"{tier}: mu={L['mu']:.3f} optimum H={L['H'][L['k_opt']]:.4f} "
              f"ground state H={L['H'][L['k_gnd']]:.4f} at distance "
              f"{int(L['dist'][L['k_gnd']])}; other minima: {len(L['local']) - 1} single-flip, "
              f"{len(sw)} with swaps, distances "
              f"{np.bincount([int(L['dist'][k]) for k in sw], minlength=L['n'] + 1).tolist()}")
    for ax in axes.flat:
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bdbdbd")
    handles = [
        plt.Line2D([], [], ls="", marker="o", ms=4, color=CLOUD, label="one plan"),
        plt.Line2D([], [], ls="", marker="*", ms=12, color=OPT, label="best affordable plan"),
        plt.Line2D([], [], ls="", marker="D", ms=7, color=GROUND,
                   label="lowest state with the budget price"),
        plt.Line2D([], [], ls="", marker="o", ms=10, mfc="none", mec=LOCAL, mew=2,
                   label="trap: no affordable one-cell change or swap improves it"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5,
               labelcolor=INK)
    fig.suptitle("Energy landscape of the habitat Hamiltonian (lower H is better)", x=0.01,
                 ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    out = ROOT / "figures/energy_landscape.png"
    fig.savefig(out, bbox_inches="tight")
    with open(ROOT / "results/landscape_local_minima.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("->", out)


if __name__ == "__main__":
    main()
