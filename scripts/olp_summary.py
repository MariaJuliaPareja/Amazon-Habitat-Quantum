"""Write results/OLP_SUMMARY.md from the OLP result CSVs (run unattended at the end of the jobs)."""

from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"


def read(name):
    """Read a result CSV whose later rows may carry extra columns (olp_backends.append writes the
    header of the first row only; BF-DCQO rows add last_iter_p_near after the SA rows)."""
    p = R / name
    if not p.exists():
        return None
    rows = list(csv.reader(p.open(newline="")))
    head, body = rows[0], rows[1:]
    width = max(len(r) for r in body) if body else len(head)
    extra = {"olp_solve.csv": ["last_iter_p_near"]}.get(name, [])
    head = head + (extra + [f"extra_{k}" for k in range(width)])[: width - len(head)]
    return pd.DataFrame([r + [""] * (width - len(r)) for r in body], columns=head)


def md(df):
    if df is None or not len(df):
        return "_no rows yet_"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


out = ["# OLP run: Ket vs QLM (myQLM) vs Qiskit, BF-DCQO and SA on Ch4",
       "",
       f"Written automatically {dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M} UTC from the OLP run "
       "results. "
       "QLM is Eviden's myQLM (CLinalg simulator) on the OLP, not Qaptiva at LNCC. All quantum "
       "runs are classical state-vector simulations. Same circuit (qhack.bfdcqo.trotter_terms) "
       "and same loop (qhack.bfdcqo.bf_loop) on every backend.",
       ""]

t = read("olp_timing.csv")
out += ["## 1. Same circuit on three simulators (time per BF-DCQO state, fidelity vs Ket)", ""]
if t is not None:
    piv = t.pivot_table(index=["case", "n"], columns="backend", values="seconds_median",
                        aggfunc="first").reset_index().sort_values("n")
    out += [md(piv), "", "Lowest fidelity vs Ket: "
            f"{pd.to_numeric(t.fidelity_vs_ket).min():.10f}", ""]
else:
    out += ["_no rows yet_", ""]

s = read("olp_solve.csv")
out += ["## 2. Small (12) and medium (20): per-shot quality (mean over seeds)", ""]
if s is not None:
    for c in ("p_opt", "p_near", "p_feas", "seconds"):
        s[c] = pd.to_numeric(s[c], errors="coerce")
    g = (s.groupby(["tier", "solver"])[["p_opt", "p_near", "p_feas", "seconds"]].mean()
         .reset_index())
    g[["p_opt", "p_near", "p_feas"]] = g[["p_opt", "p_near", "p_feas"]].map(lambda v: f"{v:.2e}")
    g["seconds"] = g["seconds"].round(1)
    out += [md(g), ""]
else:
    out += ["_no rows yet_", ""]

big = read("olp_large.csv")
out += ["## 3. Large (200): Fog of War with toolkit BF-DCQO chunks per backend", ""]
if big is not None:
    out += [md(big[["solver", "run", "H", "coverage_term", "connectivity_term", "isolated_blocks",
                    "cells", "budget_used", "chunks", "seconds"]]), ""]
else:
    out += ["_no rows yet_", ""]
out += ["Reference (laptop, results/large_benchmark.csv): SA whole map mean -1.860 (best -1.8881), "
        "exact chunks -1.8738, null model mean -1.830, project BF-DCQO mean -1.819.", ""]
(R / "OLP_SUMMARY.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
