# Other methods (not in the final comparison)

The final comparison (`results/final/`, `figures/final/`, the viewer's "Final: four methods" tab,
`overview/results_summary.pdf`) uses four methods only: simulated annealing (SA), quantum
annealing (QA), QAOA (the repo's CVaR-QAOA, p = 3) and BF-DCQO (toolkit version). Everything
below was run earlier and is kept as it was, with no new runs. The viewer's "Other methods" tab
reads most of these files.

| method | where the results are | script |
|---|---|---|
| uniform random sampling | rows `uniform random*` in `results/cmp_*.csv`, `results/large_cmp_*_all.csv` | `scripts/quantum_compare.py`, `scripts/large_compare.py` |
| plain QAOA p = 1 and p = 3 (expectation, no CVaR) | rows `QAOA p=1`, `QAOA p=3`, same files | same |
| warm-start QAOA p = 1 | rows `warm-start QAOA p=1`, same files | same |
| RQAOA | rows `RQAOA (single answer)`, same files | same |
| FALQON (30 layers) | rows `FALQON 30 layers`, same files | same |
| XY-QAOA (fixed number of cells k, with and without penalty, k sweeps) | rows `XY-QAOA *`, same files; `results/xy_k6_medium_0.csv` | `scripts/large_compare.py`, `scripts/xy_k6_medium.py` |
| DCQO with no bias field | rows `DCQO, no bias*`, same files | same |
| BF-DCQO, project version (6 x 4000, warm start) | rows `BF-DCQO project*`, same files; `results/fow_bfdcqo_0.json` | `src/bf_dcqo.py` |
| BF-DCQO last iteration only | rows `BF-DCQO last iteration`, same files | same |
| SA with restarts (hard budget, and on the same QUBO), Ket | rows `SA restarts *`, same files; `results/ket_sa_*.csv` | `scripts/quantum_compare.py`, `scripts/large_compare.py`, `scripts/ket_sa.py` |
| null model (Fog-of-War loop with no circuit) | rows `null model*`; `results/fow_null_0.json` (export is empty: H = 4.0, no cells, a known bug of the `--solver null` export) | `src/fog_of_war_demo.py` |
| exact chunk solve in Fog of War (brute force) | `results/fow_exact_0.json`, `results/large_benchmark.csv` | `src/fog_of_war_demo.py`, `scripts/large_benchmark.py` |
| MILP (HiGHS, Gurobi), MIQP, SA hard budget, SA on the penalised QUBO with repair, greedy | `results/classical_large.json` (the certified optimum H* = -1.888052 is the reference line of the final comparison) | `src/classical_benchmarks.py` |
| alternative slack Hamiltonian | `results/alt_ham_*.csv` | `scripts/alt_hamiltonian.py` |
| HUBO formulation and BF-DCQO on it | `results/hubo_small.csv` | `scripts/hubo_bfdcqo.py`, `scripts/hubo_gap.py` |
| spectrum and landscape studies | `results/eigen_spectrum.csv`, `results/landscape_local_minima.csv`, `results/when_quantum.csv` | `scripts/eigen_spectrum.py`, `figures/energy_landscape.py`, `scripts/when_quantum.py` |
| PennyLane QAOA of the team notebook | the team notebook (`challenge4_habitat_protection_qaoa*.ipynb`), not re-run | notebook |
| hard-target formulation, CP-SAT, D-Wave QPU maps | `habitat anneling/` (teammates' folder) | `habitat anneling/run.py` |
| D-Wave QPU summaries (teammates, small and medium, 1000 reads) | `results/side/qa_qpu_teammates.csv` (removed from the final comparison: no hardware runs of our own and no hardware access) | teammates' `solucao_*_qpu.json` |
| clique embedding of each instance on ideal D-Wave graphs (Pegasus P16, Zephyr Z12/Z15; offline, no QPU) | `results/side/qa_embedding.csv` (removed from the final comparison for the same reason) | `scripts/qa_embedding.py` |

Notes
- The XY-QAOA and null-model rows are excluded from the final comparison by Kevin's scope rule
  (2 Dec): the final QAOA is the repo's `run_qaoa(p=3, cvar_alpha=0.1)`.
- `fow_null_0.json` stays as it is; it is not used by any final output.
- Null-model finding (kept here, not in the final comparison: it would remove BF-DCQO's circuit
  from the project). `results/large_benchmark.csv` (30 Nov, project BF-DCQO, 5 runs each) on the
  200-cell map: the null model ended at H = -1.87385 to -1.77294, four of its five runs on plans
  the project BF-DCQO runs also reached, in 2.7-4.7 s per run against 330-570 s. On the 20-cell
  chunks (median of 7, `results/large_cmp_*_0_all.csv`) its P(opt) is 3.8e-4, against 1.3e-4
  for the project BF-DCQO and 2.6e-3 for the toolkit BF-DCQO of the final comparison. This null
  copies the project loop, so it is not the matched control for the toolkit version (that would
  be the toolkit's S99 null, not run on Challenge 4) [measured].
- Fog of War with exact chunk solves (same file, one run) ends at H = -1.87385, 0.75 % above the
  certified optimum: the decomposition itself costs little (used in the PDF, section 7)
  [measured / derived].
- QA in the final comparison is simulated only (digitized annealing); we have no quantum hardware
  (Kevin, 2 Dec).
