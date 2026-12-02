# Project state: Amazon Habitat Quantum (Challenge 4)

Updated 2026-12-01 by Kevin (branch `kevin`). Tags: [measured] from a script or log in this repo,
[derived] worked out, [inferred], [assumed], [unverified] not re-run here.

The organisers' data used for this update (official `meta.json` for small and medium, and
`data/processed/`) was kept out of the repository due to privacy concerns (see section 5).

## Final comparison (2026-12-02, local branch `unified`, pushed as `unification`)

Branch `unified` = `kevin` + `origin/feat/visualizer` (viewer, certified MILP optimum of the large
map, `src/classical_benchmarks.py`). The final outputs use **four methods only** (Kevin, 2 Dec):
SA, QA, QAOA, BF-DCQO. Everything else is indexed in `results/final/OTHER_METHODS.md`.

Later on 2 Dec, `origin/feat/visualizer` was merged again (Maju's 577f133, 7ddaf5e). Taken: the
audit in `results/unified/` and `scripts/unify_results.py`. Its inputs moved to
`results/unified/inputs/` and the two team notebooks to `notebooks/`; re-running it gives the
committed report again, apart from float noise in the last digit [measured]. Not taken: the
viewer's second four-method table (it reads `cmp_*.csv`; the Final tab reads `results/final/`), the
one-frame large plans (side methods only), and the `src/fog_of_war_demo.py` change (it dropped
`src/config.py`). Files for readers are now in `overview/`: `results_summary.pdf` (was
`report/internal_summary.pdf`), `viewer.html` (was `viewer/index.html`), the submitted notebook
and the two full-map GIFs.

| method | what runs | parameters (`src/config.py` section 3b) |
|---|---|---|
| SA | dwave-samplers `SimulatedAnnealingSampler` (the teammates' SA) | 1000 reads, Ocean default schedule, seeds 0-2 |
| QA | digitized annealing (gate simulation, 50 steps, T = 25); no D-Wave hardware access | one simulated state, sampled |
| QAOA | the repo's `run_qaoa(p=3, cvar_alpha=0.1)` (Ket), not the PennyLane notebook QAOA | COBYLA maxiter 120, 200,000 final shots |
| BF-DCQO | toolkit version (`qhack.bfdcqo`) | 10 x 1000 shots per shot; 6 x 4000 per chunk in Fog of War |

Fog of War is used for BF-DCQO only. SA runs on all 200 cells at once. QA, QAOA and BF-DCQO are
state-vector simulations (we have no quantum hardware) and 200 qubits cannot be simulated, so all
four are also measured on the 7 Fog-of-War subproblems of 20 cells.
Every plan is re-scored by one scorer (`scripts/unified_score.py`, all teammates' plans match).

Results [measured]; files in `results/final/`, figures in `figures/final/`:
- Per sample, P(optimal) small / medium / large chunks (median of 7): SA 0 / 0 / 0; QA simulated
  6.5e-4 / 2.5e-4 / 1.9e-3; QAOA 1.1e-2 / 7.6e-4 / 1.1e-3;
  BF-DCQO 1.1e-3 / 5.3e-4 / 2.6e-3; random guess 2.4e-4 / 9.5e-7 / 9.5e-7 (`summary.csv`).
- SA misses the optimum on small and medium because the budget is a price: the lowest priced
  plan is a cheaper plan (duality gap, `figures/final/f3_duality.png`). SA's best plan is 5.8 %
  worse in H on small, 2.3 % on medium. A quantum annealer sampling the same priced QUBO would
  face the same gap [inferred].
- Large map, gap of the final plan to the certified optimum H* = -1.888052 (`large_map.csv`):
  SA on the whole map with the unbalanced penalty at the whole-map weights of
  `src/classical_benchmarks.py` (l1 0.2, l2 0.05): 0.0 % on 3 of 3 seeds (1.0-1.9 % of reads
  optimal); SA with the price at the config MU (3.22): 2.2-5.3 %; SA with the chunk penalty
  weights (l1 0.9, l2 0.1): 30.6 %; BF-DCQO in Fog of War: 4.3-10.1 % (7 runs, median 5.0 %).
  The budget encoding matters more than the solver at this size.
- QA and QAOA on the whole map: not run, a 200-qubit state cannot be simulated [derived].
- No quantum hardware: the teammates' D-Wave QPU summaries and the offline clique-embedding
  estimate were removed from the final outputs (Kevin, 2 Dec: no hardware runs of our own, and no
  hardware to come). They are kept in `results/side/` (`qa_qpu_teammates.csv`,
  `qa_embedding.csv`) and indexed in `results/final/OTHER_METHODS.md`.
- Backends: BF-DCQO on Ket, Qiskit Aer and myQLM give the same states (fidelity >= 0.9999997);
  Qiskit Aer is fastest. QAOA (120 evaluations, 200,000 final shots), clean rerun on the laptop
  with nothing else running (`backend_qaoa.csv`): small Ket 7.3 s vs Qiskit 3.4 s, P(opt) 0.0109
  vs 0.0107, TVD 0.034; medium 208.3 s vs 116.2 s, P(opt) 7.6e-4 vs 8.1e-4, TVD 0.167. The COBYLA
  path differs between simulators. Correction: our first clean rerun had medium Qiskit at
  1713.9 s (`backend_qaoa_pre_aer.csv`) because qhack's Qiskit `run_qaoa` trained on
  `qiskit.quantum_info.Statevector`; one training evaluation at 20 qubits takes Ket 1.49 s,
  quantum_info 13.2 s, Aer 0.64 s (`backend_qaoa_eval.csv`, states agree). Since toolkit commit
  37b995e (D-19) it trains on Aer; P(opt) and P(budget) are unchanged, only time [measured].
- Duality gap is exact: on small and medium no price mu >= 0 makes the optimum within budget the
  minimum of the priced QUBO (`scripts/duality_check.py`, every plan enumerated) [derived].

Fixed overnight: (1) the large-map SA H = +1.15 of the teammates' run comes from MU = 6.94 (too
high: the plan spends 29 % of B); (2) dwave-samplers with `seed=0` returned 1000 identical reads
in one state, so every SA call uses `seed + 1`; (3) `load_reference()` in
`src/fog_of_war_demo.py` now reads the `optimum`, `sa_hard` and `sa_qubo` fields of
`results/classical_large.json`; (4) viewer: new default tab "Final: four methods", Benchmark tab
renamed "Other methods", cap text from the export's `params.cap`, duplicated `budgetStory` branch
merged. Not done: QA in Fog of War and QAOA in Fog of War (dropped by Kevin's scope rule), any
QPU run (no hardware access), any LNCC run.

Reproduce (from the repo root, `qhack` toolkit installed, organisers' `conserv` package and data
as arguments where shown):

```
python -I scripts/unified_score.py
python -I scripts/sa_dwave.py
python -I scripts/fow_bfdcqo.py <seed> [qiskit|ket|qlm]
python -I scripts/backend_qaoa.py <conserv_parent> <data> [small,medium]
python -I scripts/backend_qaoa_eval.py <conserv_parent> <data>
python -I scripts/duality_check.py <conserv_parent> <data>
python -I scripts/final_tables.py
python -I figures/final_figures.py
python scripts/make_manifest.py; python -m http.server  # then open /overview/viewer.html
```

## 0. Parameters: `src/config.py` (2026-12-01)

Every parameter and switch now lives in `src/config.py`; the scripts read it. The Hamiltonian,
with its values in the units of the formula:

    H(x) = sum_h (1 - u_h)^2 - BETA sum_{(i,j) in E} x_i x_j - GAMMA sum_i p_i x_i + MU sum_i c_i x_i / B

| size | BETA | GAMMA | cap a_ih at D_h | MU |
|---|---|---|---|---|
| small (12 cells) | 0.10 | 0.10 | no | per instance: smallest grid value whose minimum is within budget |
| medium (20 cells) | 0.10 | 0.10 | no | same |
| large (200 cells) | 0.05 | 0.05 | yes | same, per chunk |

Small and medium therefore do **not** share the large weights; a rerun of large at 0.10 is open.
The small/medium code evaluates H/2 (same plans and per-shot results), so it uses BETA/2
internally; earlier text in this file that says "beta = gamma = 0.05" for small/medium means that
half-scale value. Refactor check [measured]: model coefficients for small and medium, and the
exact Fog of War result on large (H = -1.87385), are identical before and after.
`src/prepare_data.py` now also takes its weights and the cap from the config (small/medium: no
cap), so a regenerated `data/processed/*/problem.npz` (local only, not used by the results) differs
from the old one on medium.

Switches in `config.RUN` choose the methods of `scripts/large_compare.py` (reduced scope: BF-DCQO,
Ket SA, null model on; FALQON, classical SA, quantum annealing, other quantum methods off).

## 1. Where things stand

| Piece | Status | Where |
|---|---|---|
| Data validation and preprocessing, all three instances | done; rerun today with official `meta.json` for small and medium | `src/prepare_data.py`, `data/processed/` |
| Official `meta.json` for small and medium | **available** in the organisers' challenge folder; used for all results here, not committed (privacy) | `data/amazon/{small,medium}/meta.json` (local only) |
| Exact constrained optimum, small and medium | done by enumeration [measured] | section 3 |
| Fog-of-War explorer (PFS discover, swap cells, budget cap, fill) | done, exact chunk solver | `src/fog_of_war_demo.py` |
| BF-DCQO in Ket, chunk hook | done | `src/bf_dcqo.py` |
| BF-DCQO vs brute force on `large` chunks | rerun 2026-12-01 after the config refactor: exact optimum 5/6 warm, 6/6 cold [measured] | `python tests/test_bf_dcqo.py` |
| Full Fog-of-War with BF-DCQO on `large` | done, 5 runs, with null model, exact chunks and global SA [measured] | section 3b, `results/large_benchmark.csv` |
| Quantum-method comparison on small (3 seeds) and medium (seed 0), per-shot metrics | done [measured] | `results/cmp_*.csv`, `scripts/quantum_compare.py` |
| HUBO (higher-power budget penalty) check | done [measured] | `results/hubo_small.csv`, `scripts/hubo_*.py` |
| SA (dwave-samplers) | done 2026-12-02 (`scripts/sa_dwave.py`) [measured] | section "Final comparison" |
| D-Wave QPU, hybrid CQM | dropped 2026-12-02: no hardware access; QA is simulated | |
| Greedy | greedy in `src/classical_benchmarks.py` (large) | |
| LNCC run | not started (needs LNCC access through VPN and JupyterHub) | |
| Ket vs QLM (myQLM, not LNCC) vs Qiskit, small/medium/large | done on the OLP [measured] | section 3c, `results/OLP_SUMMARY.md` |
| Per-shot comparison of every method on large (8 real chunks) | done [measured] | section 3d, `results/LARGE_COMPARE.md` |
| Ket's classical solver `ket.qulib.simulated_annealing` as baseline | done on small, medium, large chunks and large Fog of War [measured]; all 200 cells at once not run | `scripts/ket_sa.py`, `results/ket_sa_*.csv`, section 3f |

## 2. New material folded in today

- `src/bf_dcqo.py` and `tests/test_bf_dcqo.py`: the loose copies sent today are byte-identical to
  the ones in the zip snapshot.
- `reference/qiskit_qubo_cvar.py`: Gemini-written alternative QUBO with CVaR-QAOA, kept as
  reference, not wired in (ported to Qiskit on 2026-12-01; the project no longer uses the
  other framework). Coverage `alpha (a.x - 1)^2 - beta a.x`, connectivity `gamma`, budget with
  5 slack qubits (equality `c~.x + s = 1`, slack step 1/31 of B) or `lambda (c~.x - 0.95)^2`
  without slack. QUBO and Ising algebra checked [derived]; Qiskit port: Ising energies equal
  the QUBO to 2e-15 and sampled bit order matches the exact state [measured]. Caveat: 5 slack
  qubits take medium from 20 to 25 qubits (16 MB to 0.5 GB statevector).
- `hackathon_challenges.pdf`, Ch4 (pp. 16-19) and judging (pp. 20-21). Points that steer the work:
  "Nobody expects a quantum speedup here"; judged on formulation, solution quality, "how often your
  circuit returns good plans within budget" and how the method scales; medium is "where you can tell
  exactly how well your quantum solver does"; slack variables count toward the qubit limit;
  technical criteria 50 % (baseline, quantum methodology, benchmarking with scaling), code 20 %,
  pitch 10 %, SDG formulation and impact 20 %; code due two hours before presentations.

## 3. Facts measured today

**The scratch benchmark model is the project objective.** [measured, `objective_match.py` run]
The model in `scripts/ch4_bfdcqo_bench.py` (`-sum_h (u_h - u_h^2/2) - beta.. - gamma..`,
beta = gamma = 0.05) equals `0.5 x` the project objective in `problem.npz` (beta = gamma = 0.1)
minus 2 on small (max residual 2e-15). On medium it is not exactly affine because the project clips
`a_ih` to the deficit and the scratch model does not: cells 787 and 811 hold 401.9 and 314.1 ha of
flooded forest against a deficit of 269.2 ha. Both models pick the same constrained optimum on both
instances, so the results below hold for the project objective. (Superseded: the weights now
come from `src/config.py` for every script, see section 0; large uses 0.05, small and medium 0.10.)

| | small | medium | large |
|---|---|---|---|
| free cells | 12 | 20 | 200 |
| budget B | 15,609 | 22,472 | 74,158 |
| plans within budget | 233 / 4,096 | 10,281 / 1,048,576 | not enumerable (2^200) |
| optimum (cell ids) | 798, 799, 801, 804 | 21, 23, 798, 799, 800, 801 | certified by MILP (HiGHS, Gurobi; `results/classical_large.json`): 21, 417, 419, 422, 423, 437, 708, 757, 758, 782, 788, 795, 798, 799, 800, 801, 804, 810 |
| budget used by that plan | 99.5 % | 99.3 % | 99.8 % |
| project objective of that plan | 0.1382 | -0.6028 | -1.888052 (the exact-chunk Fog-of-War plan: -1.874) |

Large uses beta = gamma = 0.05 and caps the area, so its H is not comparable with small and medium.
All large whole-map results are in section 3f.

**Per-shot probabilities.** P_opt = a sample is exactly the best plan within budget. P_near =
within budget and within 1 % of the best H. On small and medium only the optimum lies within 1 % of
H, so **P_near = P_opt there** and one column is enough (rule fixed 2026-12-01, see section 5).
Small: mean of 3 seeds. Medium: seed 0. Large: median over the 7 Fog-of-War chunks of 20 cells that
change the plan (section 3d), not the whole map. Budget for gate-based solvers on small and medium:
price `mu cost/B` (mu = 1 small, 1.58 medium in the benchmark's half units). [measured]

| method | small P_opt | medium P_opt | large chunks P_opt | large chunks P_near | two-qubit gates (medium) |
|---|---|---|---|---|---|
| uniform random | 2.4e-4 | 9.5e-7 | 9.5e-7 | 1.9e-6 | 0 |
| **SA, budget as hard constraint** (classical baseline) | **5.4e-2** | **9.0e-3** | 2.2e-3 | **4.5e-3** | 0 |
| SA on the same penalty QUBO | 0 | 0 | 0 | 0 | 0 |
| Ket SA, tuned (56 runs), price encoding | 0 | 0 | 0 | 0 | 0 |
| Ket SA, tuned (56 runs), slack encoding K = 3 (`results/alt_ham_pershot.csv`) | 7.1e-2 | 0 | not run | not run | 0 |
| BF-DCQO, 10 iterations pooled | 1.1e-3 | 5.3e-4 | **2.6e-3** | 2.6e-3 | 1,520 |
| BF-DCQO, last iteration only | 6.9e-7 | 7.0e-7 | 3.3e-5 | 3.3e-5 | 1,520 |
| BF-DCQO project (warm start) | not run | not run | 1.3e-4 | 1.3e-4 | |
| null model (project loop, no circuit) | not run | not run | 3.8e-4 | 5.8e-4 | 0 |
| digitized annealing, 50 steps | 6.5e-4 | 2.5e-4 | 1.9e-3 | 1.9e-3 | 19,000 |
| QAOA p = 3 | 1.1e-2 | 3.4e-4 | 1.0e-3 | 1.6e-3 | 1,140 |
| CVaR-QAOA p = 3 | 1.1e-2 | 7.6e-4 | 1.1e-3 | 1.8e-3 | 1,140 |
| warm-start QAOA p = 1 | 2.4e-3 | 7.5e-5 | 1.5e-4 | 3.0e-4 | 380 |
| FALQON 30 layers | 1.9e-3 | 6.0e-5 | 1.4e-4 | 3.7e-4 | 11,400 |
| RQAOA (one answer) | 0 | 0 | 0 | 0 | 380 |
| XY-QAOA p = 2, with penalty (k = 6 medium, k = k_opt large) | n/a | 0 in 200,000 shots | 6.0e-5 | 9.0e-5 | 920 |
| uniform random over plans with that cell count | n/a | 2.6e-5 | 7.9e-6 | 1.6e-5 | 0 |

Reading: on small and medium, SA with the budget enforced finds the optimum far more often than any
quantum method. On large chunks the pooled BF-DCQO has a slightly higher median P_opt (2.6e-3
against 2.2e-3) and a lower median P_near (2.6e-3 against 4.5e-3); SA there is 30 sweeps, not tuned,
and costs microseconds per sample. The last BF-DCQO iteration almost never hits the optimum. The XY
rows in `cmp_medium_0.csv` used k = 3, 4, 5 and cannot contain the k = 6 optimum. `xy_k6_medium.py`
fills that gap: at k = 6, XY-QAOA returns a plan within budget in only 1-2 of 100,000 shots (with
or without the penalty), ten times worse than drawing 6-cell plans uniformly (2.6 per 10,000), and
never the optimum. Fixing the cell count does not encode the budget: only 10 of the 38,760
six-cell plans are affordable.

**Why the budget penalty misleads (duality gap).** [derived, measured] A linear price
`mu cost/B` does not make the constrained optimum the penalty's optimum for any mu on a 121-point
grid from 0.001 to 1000 (`hubo_gap.py`): the best affordable plan spends 99.3-99.5 % of B, and a
price high enough to stop overspending already favours a cheaper plan. Higher powers `mu (cost/B)^p` (HUBO for p >= 3) do not fix it: rank of the true optimum under
the encoding, small 82/58/46/44 for p = 1/2/3/4; BF-DCQO P_opt on small 0.105 / 0.147 / 0.130 /
0.101 % with 528 / 528 / 5,808 / 29,568 two-qubit gates. Best encoding: squared penalty, which is
still a QUBO. The project's unbalanced penalty (`src/bf_dcqo.py`) is also a relaxation of this kind,
so the same gap can occur [inferred, not measured].

## 3b. Large instance (200 cells) [measured, `scripts/large_benchmark.py`, laptop]

Fog-of-War loop (chunks of 20 cells: 12 new + 8 re-opened, budget cap 50 % then a fill pass,
beta = gamma = 0.05) with four chunk solvers, plus simulated annealing on the whole map. Same
objective H for all (lower is better). The **null model** is the BF-DCQO loop with the circuit
removed: same warm start, same bias-field updates, same 6 x 4000 samples per chunk, but bits are
drawn independently from the circuit's start state.

| solver | runs | H mean +- sd | best | worst | runs reaching -1.8738 or better | seconds per run |
|---|---|---|---|---|---|---|
| SA on the whole map (budget enforced, flip + swap moves) | 5 | -1.860 +- 0.047 | **-1.8881** | -1.7774 | 4 | 3 |
| Fog of War + exact chunks (deterministic) | 1 | -1.8738 | -1.8738 | -1.8738 | 1 | 26 |
| Fog of War + null model (no circuit) | 5 | -1.830 +- 0.044 | -1.8738 | -1.7729 | 2 | 4 |
| Fog of War + BF-DCQO (Ket simulator) | 5 | -1.819 +- 0.052 | -1.8738 | -1.7729 | 2 | 448 |

Reading:
- BF-DCQO and the null model are statistically the same (difference of means 0.011, sd about
  0.05 with 5 runs each), and they land on the same plans (-1.8738, -1.8008, -1.7729 occur in
  both). The circuit adds no measurable quality here and costs about 100 x the time in simulation.
- The quality comes from the loop: warm start, chunk choice and the bias-field update.
- Chunking costs a little: SA on the whole map finds -1.8881 (2 of 5 runs), better than the best
  any chunked run reached (-1.8738).
- All plans spend 99.1-100 % of B with 18-19 cells; forest ends at about 61 % of its target in
  every run (the budget cannot cover it, by the organisers' design).
- Worse runs differ in connectivity: they leave 1-2 blocks that touch no reserve.
- BF-DCQO runs 1-4 are being repeated on the OLP (`~/ahq/results/`), to be merged when they finish.

## 3c. Ket vs QLM vs Qiskit (OLP, 2026-11-30 20:37 to 2026-12-01 00:20 UTC, finished)

LNCC could not be used: SSH to `qlm.lncc.br` refuses both keys (laptop's, and the OLP's routed
through the laptop VPN), password login is not something an assistant may do, and the CBPF
JupyterHub (`jupyterhub.inct-cern.cbpf.br`) has no Qaptiva (`import qat` fails). So the LNCC
software stack runs as **Eviden's myQLM** (same `qat` API, CLinalg simulator) on the OLP. Results
are labelled QLM (myQLM, OLP), never LNCC.

Design: all three backends simulate the same circuit (`qhack.bfdcqo.trotter_terms`) inside the same
loop (`qhack.bfdcqo.bf_loop`); only the state-vector simulator differs. Checks before launch
[measured, OLP]: 107 toolkit BF-DCQO/QLM tests pass; fidelity Ket vs QLM vs Qiskit = 1.0000000000
at 12 qubits; one 20-cell `large` chunk gives the same plan on all three (20 s Qiskit, 44 s Ket,
93 s QLM, 2 threads each).

Jobs (`scripts/olp_run_all.sh`, unattended; it commits and pushes its results to this branch):
timing (n = 12, 16, 20, 22) -> small/medium solve (3 seeds, + SA) in parallel with large Fog of
War (toolkit BF-DCQO chunks, one run per backend), then a second large run per backend. Results:
`results/olp_*.csv`, `results/OLP_SUMMARY.md`. All jobs finished. The runner's own push failed
(the summary script could not parse `olp_solve.csv`, whose BF-DCQO rows carry one more column than
its header; fixed in `scripts/olp_summary.py`), so the results were pushed from the laptop.

Results [measured, OLP, 2 threads per job]:
- Same circuit, three simulators: time per state at 12 / 16 / 20 / 22 qubits is Ket 0.17 / 0.48 /
  9.3 / 39.2 s, QLM 0.84 / 5.6 / 18.9 / 73.8 s, Qiskit Aer 0.13 / 0.46 / 4.8 / 23.1 s. Lowest
  fidelity vs Ket 0.9999997.
- Small and medium (mean of 3 seeds, per shot): SA P(opt) 5.4e-2 / 7.9e-3; BF-DCQO 1.05e-3 on all
  three backends (small), 3.9e-4 Ket and 3.2e-4 QLM and Qiskit (medium); P(within 1 %) equals
  P(opt); medium P(within budget) 0.36. QLM and Qiskit agree exactly; Ket differs on two medium seeds
  (floating-point differences change the random draws). The best sample was the optimum every time.
- Large, Fog of War with toolkit BF-DCQO chunks (6 x 4000 shots, cold start): run 0 H = -1.794
  (Qiskit, 1295 s), -1.807 (Ket, 1435 s), -1.794 (QLM, 3794 s); run 1 H = -1.697 (Qiskit, 820 s),
  -1.704 (Ket, 1632 s), -1.697 (QLM, 4344 s). All 18 cells, budget used 98.9-99.9 %.
- Reading: the backend changes speed, not answers (QLM = Qiskit plan for plan; Ket differs only by
  rounding). The toolkit BF-DCQO chunk solver (mean -1.749 over 6 runs) did worse than the project
  BF-DCQO on the laptop (-1.819), its null model (-1.830) and global SA (-1.860), with only two
  runs per backend and a large run-to-run spread. [measured; the cause is not isolated: it differs
  from the project solver in schedule, warm start and bias update, see section 4]

## 3d. Large: per-shot comparison on real Fog-of-War chunks (2026-12-01)

The small/medium per-shot study, repeated on the large map. The whole map cannot be enumerated, so
the unit is a chunk: 20 cells with the rest of the plan fixed, exactly what a chunk solver sees.
Chunks come from the exact-chunk Fog-of-War run (24 chunks, H = -1.87385, same as section 3b);
each was enumerated (2^20 plans) for its exact optimum. Studied: the 7 chunks that change the plan
plus the first converged chunk. P(within 1 %) uses 1 % of the whole-map H. Seed 0, one run per
chunk and method; Ket and Qiskit on the laptop (8 jobs in parallel), QLM = myQLM on the OLP.
Script `scripts/large_compare.py`, summary `results/LARGE_COMPARE.md`. [measured]

Median over the 7 chunks that change the plan (means are dominated by one easy chunk, row 1):

| method | P(opt) | P(within 1 %) | P(budget) | two-qubit gates |
|---|---|---|---|---|
| uniform random | 9.5e-7 | 1.9e-6 | 0.36 (mean) | 0 |
| **SA, budget as hard constraint** | 2.2e-3 | **4.5e-3** | 1.00 | 0 |
| **BF-DCQO toolkit, 10 iterations pooled** | **2.6e-3** | 2.6e-3 | 0.84 | 1,520 |
| BF-DCQO toolkit, last iteration | 3.3e-5 | 3.3e-5 | 0.98 | 1,520 |
| digitized annealing, 50 steps | 1.9e-3 | 1.9e-3 | 0.82 | 19,000 |
| CVaR-QAOA p = 3 | 1.1e-3 | 1.8e-3 | 0.74 | 1,140 |
| QAOA p = 3 | 1.0e-3 | 1.6e-3 | 0.80 | 1,140 |
| null model (project loop, no circuit) | 3.8e-4 | 5.8e-4 | 0.54 | 0 |
| FALQON 30 layers | 1.4e-4 | 3.7e-4 | 0.62 | 11,400 |
| warm-start QAOA p = 1 | 1.5e-4 | 3.0e-4 | 0.82 | 380 |
| BF-DCQO project (warm, 6 x 4000) | 1.3e-4 | 1.3e-4 | 0.96 | |
| XY-QAOA p = 2 at k = k_opt | 1e-4 | 1e-4 | 0.2-0.3 | 920 |
| RQAOA (one answer) | 0 | 0 | | 380 |

Reading:
- SA with the budget enforced has the highest median P(within 1 %) and is the best method on 4 of
  7 chunks (the others: BF-DCQO last iteration on the easy chunk, QAOA p = 3 on one, digitized
  annealing on one). Toolkit BF-DCQO pooled has the highest median P(optimum) of all methods
  (2.6e-3 vs SA 2.2e-3) and the best median of the quantum methods on both metrics, but no single
  method wins every chunk. SA here is 30 sweeps, not tuned, and an SA sample costs microseconds.
- On large chunks the last BF-DCQO iteration concentrates on a non-optimal plan (median 3e-5),
  except on the one easy chunk (0.92). The pooled 10 iterations are what work.
- The project BF-DCQO (the one inside the large Fog-of-War runs) is worse per shot than its own
  null model (median 1.3e-4 vs 5.8e-4) and returns no near-optimal shot on 3 of 7 chunks. Its large
  H (section 3b) comes from keeping the warm-start plan and the chunk loop, not from its samples.
- Ket, Qiskit and QLM give identical distributions on all 8 chunks (time per chunk: Qiskit 42 s,
  Ket 205 s, both on the laptop under 8 parallel jobs; QLM 169 s on the OLP, so not comparable).
- Duality gap on 8 of 8 chunks (no Lagrangian price makes the constrained optimum the penalty
  minimum); the unbalanced penalty's minimum is the optimum on 0 of 8. The budget encoding is
  still the bottleneck.
- FALQON needed 7.5 h per chunk under the parallel load and is the weakest quantum method but one.

## 3e. Eigenstates of the cost Hamiltonian, small and medium (2026-12-01) [measured]

The Hamiltonian is diagonal, so its eigenstates are the plans (bit strings, leftmost = first free
cell = qubit 0) and its eigenvalues are their H including the price MU c.x / B.

| | small | medium |
|---|---|---|
| MU | 2.0 | 3.1698 |
| ground state | 1.71415 | 2.14469 |
| gap to the second state | 0.0080 | 0.0070 |
| highest | 8.644 | 21.79 |
| budget-constrained optimum | 2.12856, 82 states below | 2.54415, 220 states below |

The ground state is **not** the optimal plan (duality gap, section 3). The lowest states and the
optimum are in `results/eigen_spectrum.csv`, written by `scripts/eigen_spectrum.py` (needs the
`conserv` package and the `meta.json` files, which are not in this repository). The full spectrum
is not written, because the organisers' data was kept out due to privacy concerns. Large (200
cells) cannot be enumerated.

    python -I scripts/eigen_spectrum.py <conserv_parent> <data>

**Energy landscape** (`figures/energy_landscape.png`, `figures/energy_landscape.py`,
`results/landscape_local_minima.csv`) [measured, every plan enumerated]:
- Left panels: H of every plan against budget used. The price line touches a cheaper plan first
  (the duality gap in one picture).
- Right panels: H of affordable plans against distance from the optimum. A trap is an affordable
  plan that no affordable change improves.

| | small | medium |
|---|---|---|
| traps for one-cell changes (budget enforced) | 150 | 5,965 |
| traps when swaps (one cell in, one out) are also allowed | 1 | 2 |
| best trap with swaps: H, cells from the optimum | 0.1462, 3 (799, 801, 811: also the price's lowest state) | -0.5907, 3 (784, 798, 799, 800, 801) |

Reading: with one-cell changes, a plan near the full budget can only drop cells, so thousands of
plans are dead ends for single-flip SA (the small/medium SA baseline uses single flips). With swaps
almost none remain, so these landscapes have no tall barriers between good plans [inferred]. This
does not support a tunnelling advantage at these sizes (see the literature sweep in the toolkit,
`research/ch4_advantage_sweep.md`).

## 3f. Large lattice: all whole-map results (2026-12-01) [measured]

200 free cells, beta = gamma = 0.05, area capped. H of the final plan, lower is better. All rows
except the whole-map SA are the Fog-of-War loop with the named chunk solver.

| solver | runs | H mean | best | worst | cells | budget used | seconds per run | file |
|---|---|---|---|---|---|---|---|---|
| SA on the whole map, budget enforced | 5 | -1.860 | **-1.888** | -1.777 | 18-19 | 99.1-100 % | 3 | `large_benchmark.csv` |
| exact chunks (reference, deterministic) | 1 | -1.874 | -1.874 | -1.874 | 18 | 99.1 % | 26 | `large_benchmark.csv` |
| null model (no circuit) | 5 | -1.830 | -1.874 | -1.773 | 18 | 99.1-99.9 % | 4 | `large_benchmark.csv` |
| BF-DCQO project | 5 | -1.819 | -1.874 | -1.773 | 18 | 99.1-99.9 % | 448 | `large_benchmark.csv` |
| BF-DCQO toolkit (Ket, Qiskit, QLM; OLP) | 6 | -1.749 | -1.807 | -1.697 | 18 | 98.9-99.8 % | 820-4,344 | `olp_large.csv` |
| Ket SA, tuned, 14 runs per chunk | 2 | -1.449 | -1.449 | -1.449 | 17 | 91.8 % | 872-963 | `ket_sa_large_fow.csv` |

Notes:
- The 6 toolkit runs are 2 per backend; Qiskit and QLM give identical plans, so they are not 6
  independent runs.
- Ket SA gave the same plan in both runs: 17 cells, forest 59 %, flooded forest 90 %, wetland 92 %,
  grassland 110 % of target, no isolated block.
- A later single run of BF-DCQO project (`results/selected_plans.csv`) gave -1.716, below the worst
  of the five above. Not reproducible (Ket's sampler is unseeded); cause not investigated.
- The cells of one plan each for exact chunks, Ket SA and BF-DCQO project are in
  `results/selected_cells.csv`. The global SA plan is not saved.

**Ket SA per chunk** (`ket_sa_large_chunks.csv`, 56 runs per chunk, price encoding). Rows 0-5 and 7
change the plan; row 8 is already converged.

| chunk row | 0 | 1 | 2 | 3 | 4 | 5 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| price mu | 2.66 | 0.32 | 2.15 | 1.82 | 1.42 | 1.51 | 1.52 | 1.36 |
| P(optimum) | 0 | 0.018 | 0 | 0 | 0 | 0 | 0 | 0 |
| P(within 1 %) | 0 | 0.91 | 0 | 0 | 0 | 0 | 0 | 0 |
| P(within budget) | 1.00 | 0.96 | 1.00 | 0.98 | 1.00 | 1.00 | 0.98 | 1.00 |

With 56 runs, probabilities below about 0.02 show as 0. The per-shot comparison of the other methods
on the same chunks is in section 3d.

[derived, not tested] The unbalanced penalty used by both BF-DCQO chunk solvers
(`-l1 g + l2 g^2`, `g` = unspent budget in mean cell costs, `l1/l2` = 9) is lowest at `g = 4.5`, so
it favours leaving budget unspent. Final plans still spend about 99 % through the fill pass.

## 4. Two BF-DCQO implementations exist

Kevin's `qhack` toolkit (`qhack/bfdcqo.py`, Ket and QLM backends, tested and reviewed; the toolkit
repository is private for now) and this repo (`src/bf_dcqo.py`) differ. All from reading the code:

| | `qhack` toolkit (follows arXiv:2405.13898 and 2409.04477) | `src/bf_dcqo.py` |
|---|---|---|
| schedule | lambda = sin^2[(pi/2) sin^2(pi t / 2T)] | lambda = sin^2(pi t / 2T) |
| Trotter times | t_k = k dt | midpoints (s + 1/2) dt |
| bias rule | <Z> of best 2 % of all shots; last step sign x 5 | <Z> of best 10 % of **feasible** shots, count-weighted; no sign step |
| warm start | none | h_b = 0.5 (1 - 2 x0) from the current plan |
| budget | any QUBO given to it | built in: unbalanced penalty, l1 = 0.9, l2 = 0.1 of objective scale |
| defaults | 10 iterations x 1000 shots | 4 iterations x 4000 shots (function default; the project runs use 6 x 4000, `BF_PROJECT`) |
| backends | Ket, QLM (LNCC LinAlg) | Ket |
| CD evolution | explicit Pauli rotations | Ket `evolve` of the summed CD operator: one rotation per Pauli term, i.e. first-order Trotter (read from Ket 0.10.4 source) |
| seed | numpy sampling from the state, reproducible | `seed` is accepted but Ket's `sample` uses its own unseeded generator: runs are not reproducible |

The benchmark numbers in section 3 come from the toolkit version, not this one.

## 5. Open items

Open decisions:
- Which BF-DCQO is canonical for the pitch (section 4), or keep both and compare once on medium.
- Budget encoding: unbalanced penalty (current), squared penalty, slack qubits (Gemini file), or
  budget kept exact inside the Fog-of-War chunk loop (classical feasibility check around a
  quantum sampler).

Data: the organisers' data added in this update (official `meta.json` for small and medium, and
`data/processed/`) was kept out of the repository due to privacy concerns. The `cells.csv` files
and `large/meta.json` were already committed on `feat/fog-of-war-bf-dcqo`; this branch does not
touch them. To reproduce, copy `small/meta.json` and `medium/meta.json` from
`challenge_4_habitat_protection/data/amazon/` into `data/amazon/` and run `src/prepare_data.py`
on each instance.

Fixed 2026-12-01: small, medium and the size sweep took "within 1 %" of the benchmark energy
`(H - 4)/2` instead of H (tolerance 0.039 small, 0.046 medium in H). The rule is now 1 % of H
(`near_mask` in `scripts/ch4_bfdcqo_bench.py`); under it only the optimum counts, so P_near = P_opt.
Stored CSVs were corrected by `scripts/recompute_near.py` (checked by enumeration, no solver
rerun). The `.log` files keep the old values. Earlier statements that BF-DCQO or Ket SA put 13-85 %
or 77-100 % of samples within 1 % are withdrawn. `olp_solve.csv` `last_iter_p_near` is now blank.
Large-chunk figures already used 1 % of H and are unchanged.

Work not started:
- `src/evaluate.py` (common metrics, MILP reference for `large`).
- Port `scripts/*.py` off the organisers' `conserv` package to `src/prepare_data.py` loaders, so
  the results regenerate from this repo alone.
- Make `tests/test_bf_dcqo.py` a pytest file with assertions (now a script that prints).
- LNCC run of the BF-DCQO chunks.

## 6. Reproducing the results

Scripts in `scripts/` need the `qhack` toolkit installed (private for now) and take the
organisers' `conserv` package and data folder as arguments (neither is in this repo):

```
python -I scripts/quantum_compare.py scripts <conserv_parent> <data> small 0 results/cmp_small_0.csv
python -I scripts/hubo_gap.py scripts <conserv_parent> <data>
python -I scripts/hubo_bfdcqo.py scripts <conserv_parent> <data> small results/hubo_small.csv 0 1 2
python -I scripts/xy_k6_medium.py scripts <conserv_parent> <data> 0 results/xy_k6_medium_0.csv
```

Known faults: `hubo_bfdcqo.py` crashes writing its final "hard budget SA" row (CSV field mismatch)
after the p = 1..4 rows are saved; `cmp_small_0.log` was not kept (its CSV was).
`scripts/ch4_bfdcqo_bench.py` was updated today for the toolkit rename `run_bf_null` ->
`run_bf_tilted`.
