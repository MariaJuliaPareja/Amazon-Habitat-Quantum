"""Can ANY price mu >= 0 make the optimum within budget the minimum of H + mu c/B?

Exact, by enumerating every plan of small and medium. The optimum x* is the priced minimum for
some mu iff  mu (c* - c_x) <= H_x - H*  for all x: costlier plans give a lower bound on mu,
cheaper plans an upper bound. If lower > upper, no mu works (duality gap for every mu).

usage: python -I scripts/duality_check.py <conserv_parent> <data_dir>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
conserv, data = sys.argv[1:3]
sys.argv = [sys.argv[0], conserv, data, "unused"]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), conserv]
import ch4_bfdcqo_bench as b  # noqa: E402
from conserv import Instance  # noqa: E402

for tier in ("small", "medium"):
    inst = Instance.load(f"{data}/amazon/{tier}")
    X = b.all_x(inst.N)
    c = X @ inst.c
    H = b.energies(b.model(inst, 0.0), X)
    feas = c <= inst.B + 1e-9
    k = int(np.flatnonzero(feas)[np.argmin(H[feas])])
    cs, hs = c[k], H[k]
    hi, lo = c > cs + 1e-9, c < cs - 1e-9
    eq = ~hi & ~lo
    lower = max(0.0, float(np.max((hs - H[hi]) / (c[hi] - cs)))) if hi.any() else 0.0
    upper = float(np.min((H[lo] - hs) / (cs - c[lo]))) if lo.any() else np.inf
    works = lower <= upper and bool(np.all(H[eq] >= hs - 1e-12))
    print(f"{tier}: mu (H units per B) would need >= {lower * inst.B:.4f} and "
          f"<= {upper * inst.B:.4f} -> {'some mu works' if works else 'no mu works'}")
