"""Write results/OLP_SUMMARY.md from the OLP result CSVs (run unattended at the end of the jobs)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"


def read(name):
    p = R / name
    return pd.read_csv(p, keep_default_na=False) if p.exists() else None


def md(df):
    if df is None or not len(df):
        return "_no rows yet_"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


out = ["# OLP run: Ket vs QLM (myQLM) vs Qiskit, BF-DCQO and SA on Ch4",
       "",
       f"Written automatically {dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M} UTC on the OLP. "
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
