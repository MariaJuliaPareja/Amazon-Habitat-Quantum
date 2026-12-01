"""Correct the stored "within 1 %" values of small, medium and the size sweep (2026-12-01).

The old rule took 1 % of the benchmark energy (H - n_habitats)/2 instead of 1 % of H. Under the
fixed rule (ch4_bfdcqo_bench.near_mask) the only plan within 1 % of the best affordable H is the
optimum itself, on small, on medium and on all 20 instances of the size sweep. So p_near equals
p_opt for every stored distribution, and no solver has to be rerun. This script checks that
statement by enumeration, then rewrites the p_near columns in results/*.csv. The old values stay
in git history (commit 2d44b45 and earlier) and in the .log files, which are not edited.

olp_solve.csv also stored last_iter_p_near, with no last-iteration p_opt: it is left blank.
Large-chunk results already used 1 % of H and are not touched.

usage: python -I scripts/recompute_near.py <conserv_parent> <data>
"""

from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import config as C  # noqa: E402

# file -> (near column, optimum column)
FILES = {f"cmp_small_{s}.csv": ("p_near", "p_opt") for s in range(3)}
FILES |= {f: ("p_near", "p_opt") for f in (
    "cmp_medium_0.csv", "ket_sa_small.csv", "ket_sa_medium.csv", "olp_solve.csv",
    "when_quantum.csv", "xy_k6_medium_0.csv")}
FILES["hubo_small.csv"] = ("bf_p_near", "bf_p_opt")


def check(conserv, data):
    """Assert that near == {optimum} on every affected instance."""
    sys.argv = [sys.argv[0], conserv, data, "unused"]
    sys.path.insert(0, conserv)
    import ch4_bfdcqo_bench as b
    from conserv import Instance
    from ket_sa import all_x, qubo_energy
    from olp_backends import connected, restrict

    for tier in ("small", "medium"):
        inst = Instance.load(f"{data}/amazon/{tier}")
        X = b.all_x(inst.N)
        e0 = b.energies(b.model(inst, 0.0), X)
        feas = X @ inst.c <= inst.B + 1e-9
        assert b.near_mask(inst, e0, feas).sum() == 1, tier
    inst = Instance.load(f"{data}/amazon/medium")
    full = b.model(inst, 0.0)
    for n in C.SWEEP_SIZES:
        keep = connected(inst, n)
        q0 = restrict(full, keep)
        a = np.zeros(n)
        W = np.zeros((n, n))
        for i, v in q0.linear.items():
            a[i] += v
        for (i, j), v in q0.quadratic.items():
            W[min(i, j), max(i, j)] += v
        c = inst.c[keep]
        X = all_x(n)
        e0 = qubo_energy(a, W, 0.0, X)
        for f in C.SWEEP_BUDGET_FRACS:
            feas = X @ c <= f * inst.B * c.sum() / inst.c.sum() + 1e-9
            assert b.near_mask(inst, e0, feas).sum() == 1, (n, f)
    print("checked: near == {optimum} on small, medium and the 20 sweep instances")


def rewrite(name, near, opt):
    path = ROOT / "results" / name
    text = path.read_bytes().decode("utf-8")
    eol = "\r\n" if "\r\n" in text else "\n"
    rows = list(csv.reader(io.StringIO(text, newline="")))
    i, j = rows[0].index(near), rows[0].index(opt)
    changed = 0
    for r in rows[1:]:
        if r == rows[0] or len(r) <= max(i, j):
            continue
        changed += r[i] != r[j]
        r[i] = r[j]
        if name == "olp_solve.csv" and len(r) > len(rows[0]):
            r[len(rows[0])] = ""  # last_iter_p_near
    out = io.StringIO(newline="")
    csv.writer(out, lineterminator=eol).writerows(rows)
    path.write_bytes(out.getvalue().encode("utf-8"))
    print(f"{name}: {changed} of {len(rows) - 1} rows changed")


if __name__ == "__main__":
    check(sys.argv[1], sys.argv[2])
    for name, cols in FILES.items():
        rewrite(name, *cols)
