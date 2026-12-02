"""Internal 3-page summary of the final comparison (SA, QA, QAOA, BF-DCQO), written to be read
before the pitch: the challenge's questions, how we answered them, what the results mean.

Output: report/internal_summary.pdf.

Every number is read from results/final/*.csv, results/olp_timing.csv, results/cmp_*.csv,
results/large_cmp_*_all.csv, results/alt_ham_pershot.csv or results/classical_large.json;
figures from figures/final/. Run after scripts/final_tables.py and figures/final_figures.py.

usage: python -I report/make_summary.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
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
GRID = [("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
        ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#cccccc")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]


def P(text, style=body):
    return Paragraph(text, style)


def bullets(items, style=body):
    return [Paragraph(t, style, bulletText="\u2022") for t in items]


def img(name, width):
    w, h = PILImage.open(FIG / name).size
    return Image(str(FIG / name), width=width, height=width * h / w)


def table(rows, widths, header=True):
    data = [[P(f"<b>{c}</b>" if header and k == 0 else c, cell) for c in r]
            for k, r in enumerate(rows)]
    return Table(data, colWidths=[w * mm for w in widths], style=GRID)


def side(left, right, wl):
    """Image (or flowable) on the left, a list of flowables on the right."""
    return Table([[left, right]], colWidths=[wl * mm, W - wl * mm],
                 style=[("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 0)])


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


# ------------------------------------------------------------------ data
S = pd.read_csv(FIN / "summary.csv")
L = pd.read_csv(FIN / "large_map.csv")
B = pd.read_csv(FIN / "backend_qaoa.csv").set_index(["tier", "backend"])
EV = pd.read_csv(FIN / "backend_qaoa_eval.csv")
T = pd.read_csv(ROOT / "results/olp_timing.csv")
SW = pd.read_csv(FIN / "sa_whole_map.csv")
CL = json.loads((ROOT / "results/classical_large.json").read_text())
info = json.loads((FIN / "instances.json").read_text())
H_star = info["large"]["opt_H"]

INST = [("small", "small (12 cells)"), ("medium", "medium (20)"),
        ("large chunks", "large: 20-cell parts")]
ROWS = [("SA", "dwave-samplers", "SA (classical, dwave-samplers)"),
        ("QA", "digitized", "QA (simulated annealing circuit)"),
        ("QAOA", "CVaR", "QAOA (CVaR, p = 3)"),
        ("BF-DCQO", "toolkit", "BF-DCQO")]
RAND = {"small": 2.0**-12, "medium": 2.0**-20, "large chunks": 2.0**-20}


def row(fam, inst):
    return S[(S.family == fam) & (S.instance == inst)].iloc[0]


sa = L[L.family == "SA"]
sa_tuned = sa[sa.variant.str.contains("tuned on the whole map")]
sa_price = sa[sa.variant.str.contains("config rule")]
sa_chunk = sa[sa.variant.str.contains("as BF-DCQO chunks")]
sa_team = sa[sa.variant.str.contains("teammates")]
bf = L[L.family == "BF-DCQO"]
bfq = L[L.variant.str.contains(r"\[qiskit\]")].seconds.astype(float)
n_chunks = bf.note.str.extract(r"(\d+) chunks")[0].astype(int)
sw_tuned = SW[SW.mu_rule.str.contains("tuned on the whole map")]
best = {i: S[S.instance == i].sort_values("p_opt").iloc[-1] for i, _ in INST}
ratio = {}
for i, _ in INST:
    r = S[(S.instance == i) & (S.family != "SA")].p_opt.astype(float) / RAND[i]
    ratio[i] = f"{r.min():.0f}-{r.max():.0f}x"
gap = {i: 100 * float(row("SA", i).best_H_gap) / abs(info[i]["opt_H"]) for i in ("small",
                                                                              "medium")}
gates = S[S.instance == "medium"].set_index("family").two_qubit_gates.astype(float)
evals = S[S.instance == "medium"].set_index("family").circuit_evals.astype(float)
t20 = T[T.n == 20].set_index("backend").seconds_median
# classical references (side methods, same per-sample scoring)
HARD = "SA restarts (hard budget)"
_cs = pd.concat([pd.read_csv(ROOT / f"results/cmp_small_{k}.csv") for k in (0, 1, 2)])
_cm = pd.read_csv(ROOT / "results/cmp_medium_0.csv")
_cl = pd.concat([pd.read_csv(ROOT / f"results/large_cmp_{r}_0_all.csv")
                 for r in (0, 1, 2, 3, 4, 5, 7)])
sa_hard = {"small": _cs[_cs.solver == HARD].p_opt.mean(),
           "medium": _cm[_cm.solver == HARD].p_opt.mean(),
           "large chunks": _cl[_cl.solver == HARD].groupby("chunk_row").p_opt.mean().median()}
_alt = pd.read_csv(ROOT / "results/alt_ham_pershot.csv")
ket_slack = _alt[(_alt.tier == "small") & _alt.solver.str.startswith("Ket SA")].p_opt.mean()
ev = EV[EV.what.str.startswith("one state") & (EV.n == 20)]
ev_ket = float(ev[ev.backend == "ket"].seconds_median.iloc[0])
ev_qi = float(ev[ev.backend.str.contains("quantum_info")].seconds_median.iloc[0])
ev_aer = float(ev[ev.backend.str.contains("Aer")].seconds_median.iloc[0])
qm = B.loc["medium"]
qm_old = pd.read_csv(FIN / "backend_qaoa_pre_aer.csv").set_index(["tier", "backend"]).loc["medium"]
_smp = EV[EV.what.str.startswith("final sampling")]
smp = {(int(r.n), "ket" if r.backend == "ket" else "aer"): float(r.seconds_median)
       for r in _smp.itertuples()}
FQ = "FALQON 30 layers"
falqon = {"small": _cs[_cs.solver == FQ].p_opt.mean(), "medium": _cm[_cm.solver == FQ].p_opt.mean()}
CQ = "CVaR-QAOA p=3"
cvar = {"small": _cs[_cs.solver == CQ].p_opt.mean(), "medium": _cm[_cm.solver == CQ].p_opt.mean()}

_lb = pd.read_csv(ROOT / "results/large_benchmark.csv")
gap_exact = 100 * (float(_lb[_lb.solver == "exact"].H.iloc[0]) - H_star) / abs(H_star)
gap_greedy = 100 * (CL["greedy"]["E"] - H_star) / abs(H_star)
slow_old = qm_old.loc["qiskit", "seconds"] / qm_old.loc["ket", "seconds"]


def backend_table():
    rows = [["simulator: what it is, why we used it", "pros", "cons"],
            ["<b>Ket</b> (ket-lang): a quantum programming language embedded in Python, with a "
             "Rust simulator. Main platform of our toolkit; the organisers offer extra "
             "recognition to Ket projects [established].",
             "(1) Live execution: a program can read the current state and choose its next "
             "gate, so feedback methods are cheap. (2) Built-in Hamiltonian algebra, time "
             "evolution and parameter-shift gradients. (3) Fastest sampling: 200,000 shots in "
             f"{smp[(12, 'ket')]:.2f} s against {smp[(12, 'aer')]:.2f} s on Aer (12 qubits).",
             f"(1) Slower state simulation: {t20['ket']:.1f} s per 20-qubit BF-DCQO state, "
             f"{t20['qiskit']:.1f} s on Aer. (2) Single precision and an unseeded sampler: runs "
             "are not exactly reproducible. (3) Poor scaling on large nodes (LNCC needs an "
             "8-thread cap; its GPU engine gives no gain)."],
            ["<b>Qiskit Aer</b>: IBM's high-performance simulator. The most widely used "
             "reference, to check that Ket's states are right.",
             f"(1) Fastest per state: {t20['qiskit']:.1f} s (BF-DCQO) and {ev_aer:.2f} s (QAOA "
             "step) at 20 qubits. (2) Seeded, reproducible sampling. (3) Noise models for "
             "hardware-like tests (not used here).",
             "(1) Qiskit's default reference simulator is about "
             f"{ev_qi / ev_aer:.0f}x slower than Aer; it hid Aer's speed in our toolkit. "
             "(2) Reversed bit order (qubit 0 is the last bit) needs care. (3) Slower sampling "
             f"than Ket ({smp[(20, 'aer')]:.1f} s against {smp[(20, 'ket')]:.1f} s, 20 qubits)."],
            ["<b>myQLM</b>: Eviden's free version of the QLM software (CLinalg simulator). "
             "The closest thing to LNCC's Qaptiva we could run on the team server.",
             "(1) Same programming interface as LNCC's Qaptiva, so the code carries over. "
             f"(2) States agree with Ket (fidelity &gt;= {T.fidelity_vs_ket.min():.7f}). "
             "(3) Same seed, same large-map plan as Aer.",
             f"(1) Slowest here: {t20['qlm']:.1f} s per 20-qubit state. (2) Not Qaptiva's fast "
             "LinAlg simulator or its GPUs, which only LNCC has."]]
    return table(rows, [50, 68, 68])


def per_shot_table():
    head = ["method"] + [f"{n}<br/>P(opt) / P(budget)" for _, n in INST] + [
        "samples for 99 %<br/>(medium)", "2-qubit gates x<br/>circuits per run"]
    rows = [head]
    for fam, _var, name in ROWS:
        line = [name]
        for i, _ in INST:
            r = row(fam, i)
            line.append(f"{fp(r.p_opt)} / {fp(r.p_feas)}")
        m = row(fam, "medium")
        line.append("never" if m.p_opt == 0 else f"{float(m.samples_to_99):,.0f}")
        line.append("-" if fam == "SA" else f"{gates[fam]:,.0f} x {evals[fam]:.0f}")
        rows.append(line)
    rows.append(["<i>random guess</i>"] + [f"<i>{fp(RAND[i])}</i>" for i, _ in INST]
                + [f"<i>{math.log(0.01) / math.log1p(-RAND['medium']):,.0f}</i>", ""])
    return table(rows, [42, 27, 27, 30, 26, 34])


def qa_table():
    rows = [["question a judge may ask", "short answer (numbers above)"],
            ["Is there a quantum advantage?",
             "No, of any kind (section 7), and none is expected for this class (section 8)."],
            ["Then why quantum?",
             "One cell = one qubit, 20-cell chunks are hardware-sized, and the benchmark is "
             "ready for hardware (section 8)."],
            ["Why does SA score 0 on small and medium?",
             "Not because SA is weak: the price encoding makes a cheaper plan the minimum. With "
             f"the budget as a hard rule SA reaches {fp(sa_hard['small'])} / "
             f"{fp(sa_hard['medium'])}."],
            ["Why BF-DCQO for the large map?",
             "Best per sample on the 20-cell parts, short circuits "
             f"({gates['BF-DCQO']:,.0f} two-qubit gates vs {gates['QA']:,.0f} for QA), no "
             "training loop, fits Fog of War."],
            ["Would it work on real hardware?",
             "Not tested. Our runs are noiseless; a 20-qubit BF-DCQO circuit with "
             f"{gates['BF-DCQO']:,.0f} two-qubit gates is deep for today's devices [inferred]."]]
    return table(rows, [56, 130])


# ------------------------------------------------------------------ page 1
page1 = [
    P("Challenge 4, Amazon habitat: what we did, what we found, what to say", h1),
    P("Internal summary for Kevin, 2 Dec 2026. Code: branch <b>unification</b> of the team repo "
      "(local name unified). Tags: [established] = from the challenge text or a proof; "
      "[measured] = from a script in the repo; [derived] = computed from measured numbers; "
      "[inferred] = our reading.", small),
    P("Key findings", h2),
    *bullets([
        "<b>The budget encoding decides more than the solver.</b> The same SA on the full map "
        f"ends {sa_tuned.gap_pct.astype(float).min():.1f} % or "
        f"{sa_team.gap_pct.astype(float).max():.0f} % from the optimum depending only on how "
        "the budget enters H (section 4). [measured]",
        "<b>The circuits find the optimum, but there is no quantum advantage.</b> QA, QAOA and "
        "BF-DCQO all sample the exact optimum and none dominates; a well set-up classical "
        "solver does as well or better at every size (sections 5 and 7). [measured]",
        "<b>Breaking the map into chunks costs little; the chunk solver costs most.</b> Fog of "
        f"War with every 20-cell chunk solved exactly ends {gap_exact:.2f} % above H* (one "
        f"run); with BF-DCQO, {rng(bf.gap_pct)}. [measured]",
        "<b>This map is easy for classical methods.</b> Greedy ends "
        f"{gap_greedy:.0f} % above H*, SA with the budget as a hard rule finds H* in "
        f"{CL['sa_hard']['hits']} of {CL['sa_hard']['seeds']} seeds (about "
        f"{CL['sa_hard']['time_mean']:.0f} s each), and MILP proves it in "
        f"{CL['milp_highs']['time']:.0f} s. [measured]",
        "<b>Classical computing does three jobs here.</b> It certifies the optimum "
        "(enumeration, MILP), so P(opt) and the gaps can be measured at all; it sets the bar "
        "(SA, greedy); and it holds the quantum part together (the Fog of War loop and budget "
        "split, the optimiser inside QAOA, the bias-field updates of BF-DCQO). [inferred]",
    ]),
    P("1. The challenge in one paragraph", h2),
    P("Choose which free hexagonal cells (36 km<super>2</super> each) of a landscape around Boa "
      "Vista to protect, without exceeding a budget B, so that each habitat gets close to its "
      "protection target and the protected cells form connected blocks attached to existing "
      "reserves. Three instances: <b>small</b> (12 free cells) and <b>medium</b> (20), where "
      "every plan can still be checked, and <b>large</b> (200), \"too large for one circuit\", "
      "which must be broken down. The organisers ask three things: <b>how you encode the "
      "budget, how often your circuit returns good plans within budget, and how your method "
      "would scale</b>. They state that nobody expects a quantum speedup at this size and that "
      "quantum advantage is not a requirement; the technical judges score the classical "
      "baseline, the quantum methodology, and benchmarking with scaling. [established]"),
    P("2. Our model: one energy H per plan, lower is better", h2),
    P("Each free cell i is one variable (one qubit): x<sub>i</sub> = 1 means \"protect it\". "
      "Each hint of the challenge becomes one term of H:"),
    table([["challenge hint", "term in H", "what it does"],
           ["Every habitat needs its share",
            "sum<sub>h</sub> (1 - u<sub>h</sub>)<super>2</super>, u<sub>h</sub> = share of the "
            "missing hectares of habitat h that the plan covers",
            "0 when every target is met exactly; grows with the shortfall"],
           ["Fragments are weaker than blocks",
            "- beta x (number of neighbouring pairs both protected)",
            "rewards contiguous blocks"],
           ["Attach to existing reserves",
            "- gamma x sum<sub>i</sub> p<sub>i</sub> x<sub>i</sub>, p<sub>i</sub> = protected "
            "neighbours of cell i", "rewards cells next to reserves"],
           ["Land has a price", "rule: sum<sub>i</sub> c<sub>i</sub> x<sub>i</sub> &lt;= B",
            "the budget; how it enters H is question 1"],
           ["Some land is not available", "towns and mines are not variables",
            "already protected land counts toward targets"]],
          [42, 84, 60]),
    P(f"beta = gamma = {info['small']['beta']:.2f} on small and medium, "
      f"{info['large']['beta']:.2f} on large (plus a cap so one cell cannot over-cover a "
      "habitat). These weights are our choice. [established from the code]", small),
    P("3. How we compared four methods fairly", h2),
    *bullets([
        "<b>Four methods.</b> SA: classical simulated annealing (dwave-samplers on the CPU), "
        "the baseline. QA: quantum annealing, simulated as a digitized circuit. QAOA: "
        "variational circuit (CVaR, p = 3) trained by a classical optimiser. BF-DCQO: a "
        "counterdiabatic circuit whose bias fields are updated from its own best samples. "
        "<b>No quantum hardware</b>: QA, QAOA and BF-DCQO are simulated (Ket; Qiskit Aer and "
        "myQLM as checks).",
        "<b>Same input, same scoring.</b> In each table all four sample the same QUBO (H plus "
        "the budget term), and every sample is checked against the true H and the budget.",
        "<b>Three numbers per method.</b> P(opt): share of samples that are exactly the best "
        "plan within budget. P(budget): share of samples within budget. Samples for 99 %: how "
        "many samples give a 99 % chance of seeing the optimum at least once.",
        "<b>The yardstick.</b> Small and medium: every plan checked (4,096 and 1,048,576). "
        "Large: MILP, an exact classical solver that proves its answer is optimal: "
        f"H* = {H_star:.6f}, {len(info['large']['opt_cells'])} cells. It is the reference "
        "line, not a competitor.",
    ]),
    Spacer(1, 2),
    img("f1_pershot.png", W),
    KeepTogether([per_shot_table(), P(
        "Small: mean of 3 seeds; medium: seed 0 (SA: 3 seeds); large parts: median of the 7 "
        "Fog-of-War subproblems of 20 cells that change the plan, one seed each. "
        "[measured, results/final/summary.csv]", small)]),
]

# ------------------------------------------------------------------ page 2
q1_text = [
    P("<b>Why it is a question at all.</b> All four methods minimise an energy with no rules "
      "attached (a QUBO), so the budget rule has to become part of the energy. Two ways:"),
    *bullets([
        "<b>Price</b> (Lagrange): add mu x cost / B. No extra qubits. Catch, in the figure: "
        "each dot is a medium plan; the dashed line has slope -mu. The plan that minimises "
        "H + mu x cost/B is where that line first touches the cloud, a <b>cheaper plan</b> "
        "(blue), not the best plan within budget (star). On small and medium <b>no</b> mu "
        "makes the star the minimum (the duality gap; checked over every plan, "
        "scripts/duality_check.py). A sampler that solves the priced QUBO perfectly still "
        "misses. [derived]",
        "<b>Unbalanced penalty</b>: -l1 g + l2 g<super>2</super>, g = money left. Near zero "
        "while within budget, steep when over. No extra qubits, but l1 and l2 must be tuned "
        "to the problem size. Used by BF-DCQO in Fog of War. [established, Montanez-Barrera "
        "et al.]",
    ]),
    P(f"<b>Effect on small and medium.</b> SA lands on the priced minimum: P(opt) = 0, its "
      f"best plan {gap['small']:.1f} % worse in H on small, {gap['medium']:.1f} % on medium, "
      f"although {100 * float(row('SA', 'medium').p_feas):.0f} % of its samples are within "
      "budget. [measured]"),
]
page2 = [
    P("4. Question 1: how do you encode the budget?", h2),
    side(img("f3_duality.png", 78 * mm), q1_text, 80),
    P("<b>Effect on the full 200-cell map.</b> The same SA ends at "
      f"{rng(sa_tuned.gap_pct)} from the optimum with the penalty tuned for 200 cells, "
      f"{rng(sa_price.gap_pct)} with the price, {rng(sa_chunk.gap_pct)} with the penalty "
      f"weights tuned for 20-cell chunks, and {rng(sa_team.gap_pct)} with the teammates' "
      f"mu = 6.94 (it then spends only {100 * float(sa_team.budget_used.iloc[0]):.0f} % of B; "
      "this explains their H = +1.15). <b>Answer: the encoding and its weights decide the "
      "result more than the solver does, and the weights must be tuned per size.</b> "
      "[measured]"),
    P("5. Question 2: how often do the circuits return good plans within budget?", h2),
    *bullets([
        "<b>All three circuit methods sample the exact optimum</b> on small, medium and the "
        f"20-cell parts: {ratio['small']} the random-guess rate on small, {ratio['medium']} on "
        f"medium, {ratio['large chunks']} on the parts. [measured]",
        f"<b>Best per sample:</b> {best['small'].family} on small ({fp(best['small'].p_opt)}, "
        f"about 1 sample in {1 / float(best['small'].p_opt):,.0f}), {best['medium'].family} on "
        f"medium (1 in {1 / float(best['medium'].p_opt):,.0f}), {best['large chunks'].family} "
        f"on the parts (1 in {1 / float(best['large chunks'].p_opt):,.0f}). None dominates. "
        "[measured]",
        "<b>Many circuit samples overspend:</b> P(budget) is "
        f"{S[S.family != 'SA'].p_feas.min():.2f}-{S[S.family != 'SA'].p_feas.max():.2f} for "
        "the circuits against about 1 for SA. The scorer simply discards them. [measured]",
        f"<b>Cost of a good sample differs.</b> QAOA trains {evals['QAOA']:.0f} circuits before "
        f"it samples; BF-DCQO runs {evals['BF-DCQO']:.0f} short circuits "
        f"({gates['BF-DCQO']:,.0f} two-qubit gates each on medium); simulated QA runs one long "
        f"circuit ({gates['QA']:,.0f}). [measured]",
    ]),
    P("6. Question 3: how does it scale to 200 cells?", h2),
    P("A 200-qubit state cannot be simulated (16 x 2<super>200</super> bytes), so circuits "
      "cannot take the whole map. Two routes: <b>(a)</b> classical SA on all 200 variables at "
      "once; <b>(b) Fog of War with BF-DCQO</b>: the map is explored chunk by chunk; each "
      "chunk of at most 20 cells is solved by BF-DCQO on 20 qubits with part of the remaining "
      "money, cells chosen earlier can be released, and a last pass spends what is left "
      f"({n_chunks.min()}-{n_chunks.max()} chunks per run). QA and QAOA are measured on the "
      "20-cell parts only (Fog of War is reserved for BF-DCQO)."),
    img("f2_large_map.png", W * 0.86),
    side(img("f5_maps.png", 104 * mm), bullets([
        f"<b>BF-DCQO in Fog of War ends {rng(bf.gap_pct)} above H*</b> (median "
        f"{bf.gap_pct.astype(float).median():.1f} %, {len(bf)} runs on three simulators). SA "
        f"with the tuned penalty reaches H* on {len(sa_tuned)} of {len(sa_tuned)} seeds "
        f"({100 * sw_tuned.p_opt.min():.1f}-{100 * sw_tuned.p_opt.max():.1f} % of its reads "
        "are the optimum). [measured]",
        "<b>Answer:</b> breaking the map into 20-qubit chunks lets a circuit method cover 200 "
        "cells and land within about 5 % of the certified optimum; a well-encoded classical "
        "solver on the whole map does better. [measured / inferred]",
    ]), 106),
]

# ------------------------------------------------------------------ page 3
page3 = [
    P("7. No quantum advantage, of any kind", h2),
    *bullets([
        "<b>Where SA misses (small, medium), the cause is the encoding.</b> SA lands on the "
        "priced minimum, a cheaper plan; the circuits spread their samples, so the optimum "
        "shows up among them. They win there by optimising a misleading objective less "
        "sharply. [inferred]",
        "<b>Against a properly set-up classical method, classical wins.</b> P(opt), small / "
        "medium / large parts: SA with the budget as a hard rule "
        + " / ".join(fp(sa_hard[i]) for i, _ in INST) + "; best circuit "
        + " / ".join(f"{fp(best[i].p_opt)} ({best[i].family})" for i, _ in INST)
        + f"; Ket's SA with slack bits {fp(ket_slack)} on small. Level only on the parts, "
        "within noise. Full map: SA reaches H* in "
        f"{sw_tuned.seconds.max():.0f} s or less; BF-DCQO ends {rng(bf.gap_pct)} above after "
        f"{bfq.min() / 60:.0f}-{bfq.max() / 60:.0f} min per run; MILP proves H* in "
        f"{CL['milp_highs']['time']:.0f} s. [measured]",
        "<b>Run time cannot show an advantage here:</b> every circuit result is a classical "
        "simulation that costs 2<super>n</super>. [established]",
        "<b>What we can claim:</b> the circuits learn the problem's structure (up to "
        f"{ratio['large chunks'].split('-')[1]} the random rate); BF-DCQO reaches similar "
        f"quality with {gates['QA'] / gates['BF-DCQO']:.0f}x fewer two-qubit gates than "
        "simulated QA; and the budget encoding matters more than quantum against classical. "
        "[measured]",
    ]),
    P("8. Quantum justification: why use circuits here at all?", h2),
    *bullets([
        "<b>The fit is natural, not the speed.</b> The model is a QUBO: one cell is one qubit "
        "and every term of H is a Z or ZZ rotation, so no reformulation is needed. The "
        "challenge asks for a quantum workflow benchmarked against a classical baseline, and "
        "says advantage is not required. [established]",
        "<b>The literature gives no reason to expect an advantage for this class</b> "
        "(from abstracts). Exact optimisation gains at most near-quadratic speedups "
        "(Montanaro; Gilliam et al.), which do not pay on early fault-tolerant machines "
        "(Babbush et al.; Sanders et al.). The strongest case, tunnelling through tall, thin "
        "barriers that trap SA (Denchev et al.), is matched by classical quantum Monte Carlo, "
        "parallel tempering and population annealing (Crosson and Harrow; Wang, Machta, "
        "Katzgraber). Low-depth QAOA is limited by the overlap gap property (Farhi, Gamarnik, "
        "Gutmann). The BF-DCQO runtime-advantage claim (arXiv:2505.08663) was not reproduced "
        "(Tuziemski et al.), and a classical substitute matches it "
        "(Farre et al.). Exact integer programming is the standard in conservation planning "
        "(Beyer et al.); our MILP solves the 200-cell map in "
        f"{CL['milp_highs']['time']:.0f} s. [inferred]",
        "<b>What justifies the work instead:</b> 20-qubit chunks are hardware-sized, so Fog of "
        "War is a route a real device could take (not tested); the lessons on budget encoding, "
        "P(budget) and gate counts carry over to hardware; and the benchmark (same QUBO, same "
        "scoring, certified optimum) is ready to rerun on one. Not checked: whether "
        "larger instances of this class get hard for classical solvers (this one is not: key "
        "findings). [inferred]",
    ]),
    P("9. Simulators: Ket, Qiskit Aer, myQLM", h2),
    img("f4_backends.png", W),
    backend_table(),
    *bullets([
        "<b>QAOA, clean reruns (laptop, nothing else running), medium, 120 evaluations:</b> "
        f"Ket {qm.loc['ket', 'seconds']:.0f} s, Qiskit {qm.loc['qiskit', 'seconds']:,.0f} s; "
        f"P(opt) {fp(qm.loc['ket', 'p_opt'])} vs {fp(qm.loc['qiskit', 'p_opt'])} (the classical "
        "optimiser takes a slightly different path on each). <b>Correction:</b> our first "
        f"rerun had Qiskit at {qm_old.loc['qiskit', 'seconds']:,.0f} s: the toolkit trained it on "
        f"Qiskit's reference simulator ({ev_qi:.1f} s per state vs {ev_aer:.2f} s on Aer). Fixed; "
        "Ket's earlier lead was our choice of simulator. [measured]",
        "<b>Why live execution is unused.</b> None of the four methods needs a mid-run "
        "measurement: each QAOA step rebuilds the state for new angles, each BF-DCQO "
        "iteration restarts from a new product state, and QA follows a fixed schedule. The "
        "method built on it, FALQON, scored below CVaR-QAOA: P(opt) "
        f"{fp(falqon['small'])} vs {fp(cvar['small'])} on small, {fp(falqon['medium'])} vs "
        f"{fp(cvar['medium'])} on medium. [measured, side method]",
    ]),
    P("10. For the pitch", h2),
    P("<b>Three messages.</b> (1) One energy H turns every hint of the challenge into a term, "
      "and four methods are compared on the same QUBO with the same scoring. (2) The budget "
      "encoding is the main lever: the same SA goes from the optimum to 161 % off by changing "
      "only the encoding. (3) Fog of War lets a 20-qubit method cover the 200-cell map at "
      "about 5 % from a certified optimum; the classical baseline is better, and we say so."),
    Spacer(1, 2),
    qa_table(),
    P("11. Limits", h2),
    P("beta and gamma are our choice; costs, targets and budget are the organisers' "
      "assumptions; one seed per large part; noiseless simulation only; the budget "
      "weights were tuned with the solver itself; large uses beta = gamma = 0.05 with the area "
      "cap, small and medium 0.10 without, so compare H within a size only.", small),
]


def main():
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=12 * mm, rightMargin=12 * mm,
                            topMargin=10 * mm, bottomMargin=9 * mm,
                            title="Challenge 4: final comparison (internal)")
    story, items = [], [*page1, *page2, *page3]
    k = 0
    while k < len(items):
        it = items[k]
        if isinstance(it, Paragraph) and it.style is h2 and k + 1 < len(items):
            story.append(KeepTogether([it, items[k + 1]]))
            k += 2
        else:
            story.append(it)
            k += 1
    doc.build(story)
    print("written", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
