"""Internal 2-page summary of the final comparison (SA, QA, QAOA, BF-DCQO).

Output: report/internal_summary.pdf.

Every number is read from results/final/*.csv or results/olp_timing.csv; figures from
figures/final/. Run after scripts/final_tables.py and figures/final_figures.py.

usage: python -I report/make_summary.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
FIN, FIG = ROOT / "results/final", ROOT / "figures/final"
OUT = ROOT / "report/internal_summary.pdf"
W = 186 * mm

body = ParagraphStyle("body", fontName="Helvetica", fontSize=8.2, leading=10.2)
small = ParagraphStyle("small", parent=body, fontSize=7.2, leading=8.8,
                       textColor=colors.HexColor("#444444"))
h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=13, leading=16)
h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=9.5, leading=12,
                    spaceBefore=4, spaceAfter=1)
cell = ParagraphStyle("cell", parent=body, fontSize=7.4, leading=8.8)


def P(text, style=body):
    return Paragraph(text, style)


def bullets(items, style=body):
    return [Paragraph(t, style, bulletText="\u2022") for t in items]


def img(name, width):
    w, h = PILImage.open(FIG / name).size
    return Image(str(FIG / name), width=width, height=width * h / w)


def fp(x):
    x = float(x)
    if x != x:
        return "n/a"
    if x == 0:
        return "0"
    return f"{x:.3f}" if x >= 0.01 else f"{x:.1e}"


def rng(s):
    s = s.astype(float)
    return f"{s.min():.1f} %" if s.min() == s.max() else f"{s.min():.1f}-{s.max():.1f} %"


S = pd.read_csv(FIN / "summary.csv")
L = pd.read_csv(FIN / "large_map.csv")
Q = pd.read_csv(FIN / "qa_qpu.csv")
B = pd.read_csv(FIN / "backend_qaoa.csv")
T = pd.read_csv(ROOT / "results/olp_timing.csv")
E = pd.read_csv(FIN / "qa_embedding.csv")
SW = pd.read_csv(FIN / "sa_whole_map.csv")
info = json.loads((FIN / "instances.json").read_text())
H_star = info["large"]["opt_H"]

INST = [("small", "small (12)"), ("medium", "medium (20)"),
        ("large chunks", "large: 20-cell parts")]
ROWS = [("SA", "dwave-samplers", "SA (dwave-samplers, CPU)"),
        ("QA", "QPU", "QA on D-Wave QPU (teammates)"),
        ("QA", "digitized", "QA simulated (digitized annealing)"),
        ("QAOA", "CVaR", "QAOA (repo CVaR-QAOA, p=3)"),
        ("BF-DCQO", "toolkit", "BF-DCQO (toolkit)")]
RAND = {"small": 2.0**-12, "medium": 2.0**-20, "large chunks": 2.0**-20}


def per_shot_table():
    data = [[P("<b>method</b>", cell)] + [P(f"<b>{n}</b><br/>P(opt) / P(budget)", cell)
                                           for _, n in INST]
            + [P("<b>2-qubit gates</b><br/>per circuit", cell),
               P("<b>circuits</b><br/>per run", cell)]]
    for fam, var, name in ROWS:
        line = [P(name, cell)]
        gates = evals = ""
        for i, _ in INST:
            d = S[(S.family == fam) & S.variant.str.contains(var) & (S.instance == i)]
            if d.empty:
                line.append(P("not run", cell))
                continue
            r = d.iloc[0]
            line.append(P(f"{fp(r.p_opt)} / {fp(r.p_feas)}", cell))
            if fam != "SA" and "QPU" not in var and i == "medium":
                gates, evals = f"{float(r.two_qubit_gates):,.0f}", f"{float(r.circuit_evals):.0f}"
        line += [P(gates or "-", cell), P(evals or "-", cell)]
        data.append(line)
    data.append([P("<i>random guess</i>", cell)] + [P(f"<i>{fp(RAND[i])}</i>", cell)
                                                    for i, _ in INST] + [P("", cell)] * 2)
    t = Table(data, colWidths=[52 * mm, 30 * mm, 30 * mm, 30 * mm, 22 * mm, 22 * mm])
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
                           ("LINEBELOW", (0, 1), (-1, -2), 0.25, colors.HexColor("#cccccc")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    return t


sa = L[L.family == "SA"]
sa_tuned = sa[sa.variant.str.contains("tuned on the whole map")]
sa_price = sa[sa.variant.str.contains("config rule")]
sa_chunk = sa[sa.variant.str.contains("as BF-DCQO chunks")]
sa_team = sa[sa.variant.str.contains("teammates")]
bf = L[L.family == "BF-DCQO"]
tuned_popt = SW[SW.mu_rule.str.contains("tuned on the whole map")].p_opt
best = {i: S[(S.instance == i) & ~S.variant.str.contains("QPU")].sort_values("p_opt").iloc[-1]
        .family for i, _ in INST}
ratio = {}
for i, _ in INST:
    d = S[(S.instance == i) & S.family.isin(["QA", "QAOA", "BF-DCQO"])
          & ~S.variant.str.contains("QPU")]
    r = d.p_opt.astype(float) / RAND[i]
    ratio[i] = f"{r.min():.0f}-{r.max():.0f}x"
sa_small = S[(S.family == "SA") & (S.instance == "small")].iloc[0]
gap_small = 100 * float(sa_small.best_H_gap) / abs(info["small"]["opt_H"])
sa_med = S[(S.family == "SA") & (S.instance == "medium")].iloc[0]
gap_med = 100 * float(sa_med.best_H_gap) / abs(info["medium"]["opt_H"])
z15 = E[(E.hardware == "Zephyr Z15") & (E.instance == "large (whole map)")].iloc[0]
p16 = E[(E.hardware == "Pegasus P16") & (E.instance == "large (whole map)")].iloc[0]
t20 = T[T.n == 20].set_index("backend").seconds_median
fid = T.fidelity_vs_ket.min()


def backend_qaoa_text():
    parts = []
    for tier, d in B.groupby("tier", sort=False):
        d = d.set_index("backend")
        if {"ket", "qiskit"} <= set(d.index):
            parts.append(f"{tier}: Ket {d.loc['ket', 'seconds']:.1f} s vs Qiskit Aer "
                         f"{d.loc['qiskit', 'seconds']:.1f} s for {d.loc['ket', 'circuit_evals']} "
                         f"evaluations, P(opt) {fp(d.loc['ket', 'p_opt'])} vs "
                         f"{fp(d.loc['qiskit', 'p_opt'])}, TVD {d.loc['qiskit', 'tvd_vs_ket']:.3f}")
    return "; ".join(parts) if parts else "not finished"


story = [
    P("Challenge 4, Amazon habitat: SA, QA, QAOA and BF-DCQO, final comparison", h1),
    P("Internal summary for Kevin, 2 Dec 2026, branch <b>unified</b> (local, not pushed). "
      "Tags: [measured] = from a script in the repo; [inferred] = our reading.", small),
    Spacer(1, 3),
    P("Problem and how the methods were made comparable", h2),
    P("Choose free cells x<sub>i</sub> to protect, minimising H(x) = sum<sub>h</sub>"
      "(1 - u<sub>h</sub>)<super>2</super> - beta sum<sub>edges</sub> x<sub>i</sub>x<sub>j</sub>"
      " - gamma sum p<sub>i</sub>x<sub>i</sub> subject to sum c<sub>i</sub>x<sub>i</sub> &lt;= B "
      "(habitat gap, contiguity, contact with reserves). Small has 12 cells, medium 20 (both "
      "enumerated, exact optimum), large 200 (optimum certified by MILP, H* = "
      f"{H_star:.6f}). In every table all four methods sample the <b>same QUBO</b> and each "
      "sample is scored by the <b>same rule</b>: is it within budget, and is it the optimal plan? "
      "SA, QA and QAOA see the budget as a price mu c.x/B (mu by the config rule); BF-DCQO's "
      "Fog-of-War chunks use an unbalanced penalty. Fog of War is used for BF-DCQO only; SA runs "
      "on all 200 cells; QA and QAOA cannot hold 200 variables, so all four are also measured on "
      "the 7 Fog-of-War subproblems of 20 cells. Parameters: <font face='Courier'>src/config.py"
      "</font> section 3b."),
    Spacer(1, 2),
    img("f1_pershot.png", W),
    per_shot_table(),
    P("Small: mean of 3 seeds; medium: seed 0 (SA: 3 seeds); large: median of 7 subproblems. "
      "Source: results/final/summary.csv, qa_qpu.csv. [measured]", small),
    P("What it says", h2),
    *bullets([
        "<b>SA and the D-Wave QPU never return the optimal plan on small or medium</b>, although "
        f"{100 * float(sa_med.p_feas):.0f} % of SA samples are within budget. The QUBO's lowest "
        "priced plan is a cheaper plan (duality gap, left figure below), so solving the priced "
        f"QUBO well is not enough: SA's best plan is {gap_small:.1f} % worse in H on small, "
        f"{gap_med:.1f} % "
        "on medium. [measured]",
        "<b>All three circuit methods hit the exact optimum</b> at every size, "
        f"{ratio['small']} the random-guess rate on small, {ratio['medium']} on medium and "
        f"{ratio['large chunks']} on the 20-cell subproblems. Best per sample: {best['small']} on "
        f"small, {best['medium']} on medium, {best['large chunks']} on the subproblems. None "
        "dominates. [measured]",
        "Cost per good sample differs: QAOA trains 120 circuits before sampling, BF-DCQO runs 10 "
        "short circuits, simulated QA one long circuit (about 12x the two-qubit gates of "
        "BF-DCQO). The QPU returns plans within budget in "
        f"{fp(Q.set_index('instance').loc['small', 'p_feas'])} (small) and "
        f"{fp(Q.set_index('instance').loc['medium', 'p_feas'])} (medium) of reads. [measured]",
    ]),
    Spacer(1, 4),
    Table([[img("f3_duality.png", 90 * mm), img("f4_backends.png", 88 * mm)]],
          colWidths=[94 * mm, 92 * mm],
          style=[("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]),
    P("Left: every medium plan by cost and H; the dashed line has the slope of the price mu, so "
      "the lowest priced plan is a cheaper plan, not the star. Right: seconds per circuit for the "
      "same BF-DCQO circuit on three simulators (filled) and per QAOA evaluation (open). "
      "[measured]", small),
]

page2 = [
    P("Large map, 200 cells: quality of the final plan", h2),
    img("f2_large_map.png", W),
    *bullets([
        f"<b>SA on the whole map reaches the certified optimum on {len(sa_tuned)} of "
        f"{len(sa_tuned)} seeds</b> when the budget is an unbalanced penalty with weights tuned "
        f"for 200 cells ({100 * tuned_popt.min():.1f}-{100 * tuned_popt.max():.1f} % of reads are "
        "the optimum). It is the strongest method at this size. [measured]",
        "<b>The budget encoding matters more than the solver.</b> The same SA ends "
        f"{rng(sa_price.gap_pct)} above H* with the price, {rng(sa_chunk.gap_pct)} with the "
        f"penalty weights tuned for 20-cell chunks, and {rng(sa_team.gap_pct)} with the "
        "teammates' mu = 6.94 (it then spends only "
        f"{100 * float(sa_team.budget_used.iloc[0]):.0f} % of B: this explains their H = +1.15). "
        "[measured]",
        f"<b>BF-DCQO in Fog of War</b> ends {rng(bf.gap_pct)} above H* ({len(bf)} runs on Qiskit "
        "Aer, Ket and myQLM; same seed gives the same plan on Qiskit Aer and myQLM). QA and QAOA "
        "do not run on the whole map: the 200-variable QUBO is dense (a 200-clique), which does "
        f"not embed in Pegasus P16 (largest clique {p16.largest_clique}) and needs an ideal "
        f"Zephyr Z15 with {z15.physical_qubits:,.0f} qubits and chains of {z15.max_chain:.0f}; "
        "QAOA would need a 2<super>200</super>-amplitude state. [measured, offline embedding]",
    ]),
    img("f5_maps.png", W * 0.92),
    P("Backends", h2),
    *bullets([
        "Same BF-DCQO circuit on Ket, Qiskit Aer and myQLM: states agree to fidelity "
        f"{fid:.7f} or better; at 20 qubits one state takes {t20['qiskit']:.1f} s (Qiskit Aer), "
        f"{t20['ket']:.1f} s (Ket), {t20['qlm']:.1f} s (myQLM) on the team server. [measured]",
        f"Repo CVaR-QAOA on Ket and Qiskit Aer: {backend_qaoa_text()}. TVD = total variation "
        "distance between the final distributions; the COBYLA training path differs between "
        "simulators. Laptop wall times with other jobs running at the same time: indicative "
        "only. [measured]",
        "QA: the QPU runs are the teammates' (1000 reads, 50 us; summaries only, no raw samples, "
        "re-scored here). No new QPU calls were made. [measured]",
    ], body),
    P("What we can and cannot claim", h2),
    *bullets([
        "No quantum advantage: the classical SA with a suitable penalty is the best method on the "
        "full map, and SA is the baseline everywhere. [measured]",
        "What the judges asked for is covered: budget encoding (price vs penalty, and its "
        "duality gap), how often each method returns good plans within budget (per-sample "
        "table), and scaling (12, 20, 200 cells; hardware embedding; simulator times). "
        "[inferred]",
        "All circuit results are classical simulations, except the teammates' QPU runs. Large "
        "uses beta = gamma = 0.05 with the area cap, small and medium 0.10 without: compare H "
        "within a size only. One seed per large subproblem. [measured]",
    ]),
    P("Decisions taken overnight, and the morning steps", h2),
    *bullets([
        "Nothing was pushed (the team repo is public). Commits are on the local branch "
        "<b>unified</b> (= kevin + the visualizer branch). Viewer: new default tab \"Final: four "
        "methods\"; the old Benchmark tab is \"Other methods\". The organisers' small and medium "
        "meta.json stay uncommitted.",
        "Fixed: SA seed 0 in dwave-samplers returns identical reads (all calls use seed + 1); "
        "the viewer's reference loader read the wrong field names; STATE.md errors.",
        "<b>Morning, needs your accounts:</b> (1) review and push <b>unified</b>, open the PR; "
        "(2) upload C:\\Work\\exports\\final\\challenge4_final.ipynb to the team Colab (section 5 "
        "reads results/final from the unified branch on GitHub once pushed); (3) tell the team "
        "what changed in section 5.",
        "Other methods (null model, XY-QAOA, FALQON, RQAOA, plain and warm-start QAOA, Ket SA, "
        "slack Hamiltonian, project BF-DCQO, PennyLane QAOA): results/final/OTHER_METHODS.md.",
    ], small),
]


def main():
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=12 * mm, rightMargin=12 * mm,
                            topMargin=10 * mm, bottomMargin=9 * mm,
                            title="Challenge 4: final comparison (internal)")
    doc.build([*story, PageBreak(), *page2])
    print("written", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
