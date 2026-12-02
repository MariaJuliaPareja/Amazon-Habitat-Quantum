"""Every parameter and switch of the Challenge 4 project, in one place.

All scripts in src/ and scripts/ read their settings from here. Change a value here, not in the
scripts. The values below reproduce the results in results/ (branch `kevin`, 1 Dec 2026).

-------------------------------------------------------------------------------------------------
1. THE HAMILTONIAN (lower is better)

    H(x) =  sum_h (1 - u_h)^2                       habitat term
          - BETA  * sum_{(i,j) in E} x_i x_j        contiguity term
          - GAMMA * sum_i p_i x_i                   reserve-link term
          + MU    * sum_i (c_i / B) x_i             budget term (a price, no slack qubits)

    u_h = sum_i a~_ih x_i,   a~_ih = min(a_ih, D_h) / D_h  if CLIP_AREA  else  a_ih / D_h

    x_i    1 = protect free cell i (one qubit per cell)
    a_ih   hectares of habitat h in cell i
    D_h    hectares still missing for habitat h: target T_h minus already protected A_h
    E      pairs of neighbouring free cells
    p_i    number of existing reserves touching cell i
    c_i, B cost of cell i, total budget
    The hard rule sum_i c_i x_i <= B is checked on every sample afterwards.

BETA, GAMMA and CLIP_AREA per instance size are in HAMILTONIAN below, in the units of this
formula. MU is not fixed: for each instance it is the smallest value on MU_GRID whose minimum of H
is within budget.

Note on the small/medium code (scripts/ch4_bfdcqo_bench.py): it evaluates H/2 - (number of
habitats)/2, which has the same minimisers and the same per-shot results. It therefore uses BETA/2
and GAMMA/2 internally, and its MU grid is in those half units.
-------------------------------------------------------------------------------------------------
"""

from __future__ import annotations

# ================================================================== 1. Hamiltonian
# The four habitats with a target in the challenge (savanna has no target in this region).
HABITATS = ("forest", "flooded_forest", "wetland", "grassland")

HAMILTONIAN = {
    #               BETA         GAMMA        CLIP_AREA
    "small":  dict(beta=0.10, gamma=0.10, clip_area=False),
    "medium": dict(beta=0.10, gamma=0.10, clip_area=False),
    "large":  dict(beta=0.05, gamma=0.05, clip_area=True),
    # Large uses 0.05 in the current results; set 0.10 to match small and medium (needs a rerun).
}

# Budget price MU: smallest value on the grid whose minimum of H is within budget.
MU_GRID_SMALL_MEDIUM = (0.01, 100.0, 41)        # geomspace(start, stop, num), in H/2 units
MU_GRID_CHUNK = (1e-2, 1e3, 61)                  # times the largest |coefficient| of the chunk QUBO
MU_GRID_WHOLE_MAP = (1e-2, 1e3, 31)              # same, for Ket SA on all 200 cells

# A sample counts as "near-optimal" if within budget and its H (the formula above) is within
# this fraction of the best H within budget.
NEAR_TOL = 0.01
EIGEN_N_LOWEST = 20  # scripts/eigen_spectrum.py: lowest states written per size

# ================================================================ 2. Fog of War (large, 200 cells)
CHUNK = 20          # cells per chunk (2^20 plans can still be checked exactly)
VIEW = 2            # initial visibility radius around reserves, in hexagons
SWAP = 8            # already-chosen cells re-opened in every chunk, so budget can move
CAP = 0.5           # explore phase: a chunk may spend at most CAP x the free budget
TABU = 3            # how many recent chunks stay tabu
PATIENCE = 8        # stop after this many chunks without improvement
MAX_ITERS = 60      # hard cap on chunks per phase

# ================================================================== 3. Solvers
# --- BF-DCQO, toolkit version (qhack.bfdcqo), used on small, medium and on large chunks
BF_TOOLKIT = dict(n_iter=10, shots=1000, cvar_alpha=0.02, kappa=5.0, signed_final=True,
                  n_trot=3, T=1.0)
# --- the same inside Fog of War on the 200-cell map (scripts/olp_large.py)
BF_TOOLKIT_FOW = dict(n_iter=6, shots=4000)
# --- BF-DCQO, project version (src/bf_dcqo.py), inside Fog of War
BF_PROJECT = dict(n_iter=6, shots=4000, top=0.1, hx=1.0, warm=0.5)
BF_PROJECT_PENALTY = dict(l1=0.9, l2=0.1)   # unbalanced penalty, fractions of the objective scale

# --- Ket SA: ket.qulib.simulated_annealing (Ket's own classical solver)
KET_SA = dict(
    encoding="lagrange",   # "lagrange" (price MU, best measured) or "slack" (exact, much worse)
    schedule="tuned",      # "tuned" (temperatures from the energy scale) or "default" (Ket's)
    sweeps=100,            # steps = sweeps x qubits
    runs=56,               # independent runs per instance (one plan per run)
    runs_per_chunk=14,     # inside Fog of War: runs per chunk, best plan within budget kept
    whole_map_sweeps=30,   # Ket SA on all 200 cells at once
    workers=14,            # parallel processes
    k_slack=10,            # slack qubits for encoding="slack"
    t_accept=0.8,          # T0: mean uphill move accepted with this probability
    t_ratio=1000.0,        # Tf = (objective-scale temperature) / t_ratio
    slack_A_large=1e3,     # slack penalty on the 200-cell map (encoding="slack" only)
    slack_A_grid=(1e-2, 1e7, 181),  # search grid for the exact slack penalty A
    mu_whole_map=None,     # None: picked by scripts/ket_sa.py pick_mu_whole (about 3.2)
    pick_mu_restarts=64,   # numpy SA used only to pick mu on the whole map
    pick_mu_sweeps=200,
)

# --- classical simulated annealing (placeholder in the report; kept for the old benchmarks)
SA_RESTARTS = dict(restarts=10_000, sweeps=30)   # budget enforced, per-shot benchmarks
SA_WHOLE_MAP_SWEEPS = 2000                       # scripts/large_benchmark.py global SA

# --- other quantum methods of the earlier comparison (QAOA, CVaR-QAOA, warm start, XY, FALQON)
OTHER_QUANTUM = dict(shots_final=200_000, maxiter=120, falqon_layers=30, falqon_dt=0.1)

# ================================================================== 3b. Final comparison (2 Dec)
# The four methods of the final comparison, all on the same QUBO within each table:
#   SA       dwave-samplers SimulatedAnnealingSampler, Ocean default schedule (as the teammates)
#   QA       D-Wave QPU (teammates, small and medium) and digitized annealing (gate simulation)
#   QAOA     run_qaoa(p=3, cvar_alpha=0.1), the repo's CVaR-QAOA (scripts/quantum_compare.py)
#   BF-DCQO  toolkit version, BF_TOOLKIT (per shot) and BF_TOOLKIT_FOW (Fog of War)
SA_DWAVE = dict(reads=1000)                       # reads per run (teammates used 1000)
QAOA_FINAL = dict(p=3, cvar_alpha=0.1)            # the GitHub QAOA; per-shot runs: OTHER_QUANTUM
QA_DIGITIZED = dict(n_steps=50, total_time=25.0)  # digitized annealing schedule (toolkit default)
FOW_SEEDS = (0, 1, 2)                             # BF-DCQO Fog-of-War runs (scripts/fow_bfdcqo.py)
# Fog of War is used for BF-DCQO only (Kevin, 2 Dec). SA runs on the whole map; QA and QAOA
# are measured on the 20-cell subproblems (LARGE_CHUNK_ROWS).
LARGE_CHUNK_ROWS = (0, 1, 2, 3, 4, 5, 7)          # the 7 chunks that change the plan

# --- simulators for the same BF-DCQO circuit
BACKENDS = ("ket", "qiskit")      # laptop; "qlm" needs myQLM (installed on the OLP)

# ================================================================== 4. Switches
# Which methods scripts/large_compare.py runs (reduced scope of 1 Dec 2026).
RUN = dict(
    bf_dcqo=True,
    ket_sa=True,             # run separately: scripts/ket_sa.py
    null_model=True,         # the BF-DCQO loop without the circuit (control)
    falqon=False,            # footnote only, existing numbers
    classical_sa=False,      # placeholder: to be added by the team
    quantum_annealing=False, # placeholder: to be added by the team
    other_quantum=False,     # QAOA, CVaR-QAOA, warm start, RQAOA, XY: earlier study only
)

# ================================================================== 5. Studies
SEEDS = (0, 1, 2)                                 # seeds for small/medium per-shot runs
SWEEP_SIZES = (12, 14, 16, 18, 20)                # scripts/when_quantum.py
SWEEP_BUDGET_FRACS = (0.5, 0.75, 1.0, 1.25)
SWEEP_KET_SA_RUNS = 28

# Alternative Hamiltonian from the corrected Colab notebook (scripts/alt_hamiltonian.py):
#   alpha sum_h (q_h - 1)^2 - beta sum_h q_h - gamma (links + reserve contacts)
#   + lambda (c.x / B + s - 1)^2, K slack qubits, lambda calibrated by enumeration.
ALT_HAMILTONIAN = dict(alpha=1.0, beta=0.2, gamma=0.15, k_slack=3, k_tested=(3, 5, 8),
                       lambda_start=3.0, lambda_safety=1.2)


def weights(tier: str) -> tuple[float, float]:
    """(BETA, GAMMA) of the Hamiltonian for an instance size, in the units of the formula above."""
    h = HAMILTONIAN[tier]
    return h["beta"], h["gamma"]


def geomspace(spec):
    import numpy as np

    return np.geomspace(*spec)
