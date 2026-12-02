# Challenge 4 unified results

H is not comparable across tiers. gap_abs = H − H\* and gap_rel = gap_abs / |H\*|. Budget is a fraction of B. deficit_closed_frac is the share of the remaining deficit closed, clipped at 1. pct_of_target is (already protected + hectares we add) / the total target. The two are never mixed. Full precision and every per-shot row are in `unified_results.csv`.

## Reference optima, recomputed

| tier | H* | cells | how |
|---|---:|---|---|
| small | 0.138198 | 798, 799, 801, 804 | enumeration of every plan |
| medium | -0.602817 | 21, 23, 798, 799, 800, 801 | enumeration of every plan |
| large | -1.888052 | 21, 417, 419, 422, 423, 437, 708, 757, 758, 782, 788, 795, 798, 799, 800, 801, 804, 810 | MILP cells, energy recomputed; CP-SAT plan matches |

Small |H*| is only 0.138, so a small gap_abs is a large gap_rel. Both are in the CSV.

## small

| method | H | gap_rel | budget used | feasible | p_opt |
|---|---:|---:|---:|---|---:|
| enumeration (all 2^n plans) | 0.138198 | 0 | 0.9952 | yes | — |
| penalty-QUBO global minimum (pipeline MU) | 0.146153 | 0.05756 | 0.784 | yes | — |
| CP-SAT | 0.138198 | 0 | 0.9952 | yes | — |
| SA with linear price MU | 0.146153 | 0.05756 | 0.784 | yes | 0 |
| D-Wave QPU | 0.146153 | 0.05756 | 0.784 | yes | 0 |
| Ket SA, best of 56 runs | 0.146153 | 0.05756 | 0.784 | yes | — |
| BF-DCQO toolkit, best feasible sample | 0.138198 | 0 | 0.9952 | yes | — |

Per-shot rows for this tier, with no whole-map H: 41. They are in the CSV.

## medium

| method | H | gap_rel | budget used | feasible | p_opt |
|---|---:|---:|---:|---|---:|
| enumeration (all 2^n plans) | -0.602817 | 0 | 0.9928 | yes | — |
| penalty-QUBO global minimum (pipeline MU) | -0.56568 | 0.06161 | 0.8551 | yes | — |
| CP-SAT | -0.602817 | 0 | 0.9928 | yes | — |
| SA with linear price MU | -0.589071 | 0.0228 | 0.8647 | yes | 0 |
| D-Wave QPU | -0.589071 | 0.0228 | 0.8647 | yes | 0 |
| CVaR-QAOA (notebook, slack qubits) | -0.268756 | 0.5542 | 0.8964 | yes | — |
| greedy cost-benefit (notebook), not exact | 3.98917 | 7.618 | 0.9748 | yes | — |
| Ket SA, best of 56 runs | -0.589071 | 0.0228 | 0.8647 | yes | — |
| BF-DCQO toolkit, best feasible sample | -0.602817 | 0 | 0.9928 | yes | — |

Per-shot rows for this tier, with no whole-map H: 36. They are in the CSV.

## large

| method | H | gap_rel | budget used | feasible | p_opt |
|---|---:|---:|---:|---|---:|
| MILP certified optimum | -1.88805 | 0 | 0.9978 | yes | — |
| CP-SAT | -1.88805 | 0 | 0.9978 | yes | — |
| SA with linear price MU | 1.15254 | 1.61 | 0.2909 | yes | 0 |
| Fog of War + exact chunks | -1.8738 | 0.007549 | — | — | — |
| MILP Gurobi | -1.88805 | 0 | 0.9978 | yes | — |
| MILP HiGHS | -1.88805 | 0 | 0.9978 | yes | — |
| MIQP Gurobi | -1.88805 | 0 | 0.9978 | yes | — |
| SA hard budget (classical_large) | -1.88805 | 0 | — | — | 0.9 |
| SA on unbalanced-penalty QUBO (classical_large) | -1.88805 | 0 | — | — | 0.8 |
| greedy | -1.60161 | 0.1517 | — | — | — |
| Fog of War + exact chunks | -1.87385 | 0.007522 | 0.9907 | yes | — |
| Fog of War + null model | -1.87385 | 0.007522 | 0.9907 | — | — |
| SA on the whole map, budget enforced | -1.88805 | 1.156e-06 | 0.9978 | — | — |
| Fog of War + BF-DCQO (Ket) | -1.87385 | 0.007522 | 0.9907 | — | — |
| BF-DCQO toolkit [qiskit] fog-of-war | -1.79405 | 0.04979 | 0.997 | — | — |
| BF-DCQO toolkit [ket] fog-of-war | -1.80735 | 0.04274 | 0.9891 | — | — |
| BF-DCQO toolkit [qlm] fog-of-war | -1.79405 | 0.04979 | 0.997 | — | — |
| Fog of War + Ket SA chunks | -1.44856 | 0.2328 | 0.9175 | yes | — |
| Fog of War + BF-DCQO project (one exported plan) | -1.7158 | 0.09123 | 0.9952 | yes | — |

Per-shot rows for this tier, with no whole-map H: 111. They are in the CSV.

## Penalty duality, small and medium

Enumerated E + MU·cost/B with the pipeline MU. The penalty minimum is not the constrained optimum.

| tier | penalty-min cells | feasible | rank of true optimum |
|---|---|---|---:|
| small | 799, 801, 811 | yes | 83 of 4096 |
| medium | 798, 799, 800, 801, 804 | yes | 221 of 1048576 |

## Caveats

- The large SA row in `solucao_dificil.json` uses a linear price and is not the strength of SA. The hard-budget and unbalanced-penalty SA rows from `classical_large.json`, and the whole-map SA in `large_benchmark.csv`, are separate.
- `kevin_reference.exact_objective = -1.8738` on large is Fog of War + exact chunks, not H\*.
- The no-slack notebook's large baseline is MILP-L1 + greedy local search, not exact, and that file has no saved plan. The section-5 notebook's saved run is medium CVaR-QAOA with slack qubits plus a greedy fill; its printed energy is not the project H. H in the table is recomputed.
- Gate-model probabilities in `cmp_*.csv` and `olp_solve.csv` use the scratch benchmark QUBO, not the project objective behind H\*.
- QLM means myQLM on the OLP, not LNCC. BF-DCQO rows are a simulator, not a QPU.
- Where a file has several runs and no cell list, H in the table is the best reported value. Every run is listed in the CSV caveat.
- A method with 0 hits out of N reads has p_opt_ub = 3/N in the CSV. Exact state probabilities are not given that bound.

## Conflicts and missing values

Byte-identical files skipped:
- `classical_large.json` identical to `results/classical_large.json`

Conflicts and unresolved gaps:
- NOTE small kevin_reference.exact_objective 0.1382 is a rounding of recomputed H* 0.13819809526814897; not a separate run.
- NOTE medium kevin_reference.exact_objective -0.6028 is a rounding of recomputed H* -0.602816957843336; not a separate run.
- ket_sa_small.csv Ket SA [slack, tuned, 100 sweeps]: encoding 'slack' is not one of native/hard/linear-price-MU/unbalanced; left blank
- ket_sa_small.csv Ket SA [slack, tuned, 300 sweeps]: encoding 'slack' is not one of native/hard/linear-price-MU/unbalanced; left blank
- ket_sa_medium.csv Ket SA [slack, tuned, 100 sweeps]: encoding 'slack' is not one of native/hard/linear-price-MU/unbalanced; left blank
- ket_sa_medium.csv Ket SA [slack, tuned, 300 sweeps]: encoding 'slack' is not one of native/hard/linear-price-MU/unbalanced; left blank
- hubo p=2 is a higher-power penalty, not one of the four budget encodings; left blank
- hubo p=3 is a higher-power penalty, not one of the four budget encodings; left blank
- hubo p=4 is a higher-power penalty, not one of the four budget encodings; left blank
- results/olp_solve.csv has more fields than its header. scripts/olp_summary.py names the extra field last_iter_p_near. That value is not given its own column here.
- CVaR-QAOA (notebook, slack qubits): notebook uses 3 slack qubits for the budget, not one of native/hard/linear-price-MU/unbalanced; encoding left blank
- CVaR-QAOA (notebook, slack qubits): notebook energy -1.3161 differs from recomputed project H -0.26875559689663664 by 1.0473444031033634. Left as a conflict: the notebook objective is not the project objective.
- greedy cost-benefit (notebook), not exact: notebook energy 2.6211 differs from recomputed project H 3.9891707290525105 by 1.3680707290525103. Left as a conflict: the notebook objective is not the project objective.
- NOTE project_state.md SA mean -1.860 matches the CSV at 3 decimals (-1.860238).
- NOTE project_state.md SA best -1.888 matches the CSV at 3 decimals (-1.88805).
- NOTE project_state.md exact chunks -1.874 matches the CSV at 3 decimals (-1.87385).
- NOTE project_state.md null-model mean -1.830 matches the CSV at 3 decimals (-1.829978).
- NOTE project_state.md project BF-DCQO mean -1.819 matches the CSV at 3 decimals (-1.8188760000000002).
- NOTE project_state.md toolkit BF-DCQO mean -1.749 matches the CSV at 3 decimals (-1.7489883333333331).
- NOTE project_state.md Ket SA chunks -1.449 is the 3-decimal rounding of results/selected_plans.csv. The row uses the recomputed plan.
- NOTE project_state.md medium SA restarts (hard budget) 0.009 matches cmp_medium_0.csv (0.009).
- NOTE project_state.md medium BF-DCQO (10 iterations) 0.00053 matches cmp_medium_0.csv (0.000528305164408963).
- NOTE project_state.md medium uniform random 9.5e-07 matches cmp_medium_0.csv (9.5367431640625e-07).
- NOTE project_state.md says small Ket SA is about 6% worse in H. The exported plan is now recomputed; its gap_rel is (H - H*) / |H*| on the small row.
- results/OLP_SUMMARY.md, results/LARGE_COMPARE.md and STATE.md are derived write-ups. Numeric rows come from the CSVs and JSON they cite, not from those prose tables.
- results/olp_timing.csv is circuit-timing only (no plan, no H). Not given a result row.
- results/large_chunks.csv records per-chunk H_opt of the exact fog-of-war run, not a whole-map plan. Not given a result row. The 'selected' column is a boolean, not cell ids.
- NOTE selected_plans small exact optimum matches the recomputed cells and H* at the file's rounding (0.1382).
- NOTE selected_plans medium exact optimum matches the recomputed cells and H* at the file's rounding (-0.60282).

Figures: `fig_gap_by_method.png`, `fig_budget_used.png`, `fig_feasible_qpu_vs_sa.png`.
