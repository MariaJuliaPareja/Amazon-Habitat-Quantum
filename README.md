# Amazon Habitat Quantum: choosing where to protect Amazon habitats

Rio Quantum Hack 2026, Challenge 4. We choose which cells of an Amazon landscape near Boa Vista
(Roraima) to protect under a fixed budget, so that four habitats reach their protection targets and
the protected cells form connected blocks. We write the problem as one QUBO and compare four
solvers on it: simulated annealing (SA, classical), quantum annealing (QA), QAOA and BF-DCQO. All
three quantum methods run on simulators. On the full 200-cell map the quantum solver works chunk by
chunk ("Fog of War").

**Short answer:** all three quantum methods find the exact optimum on the 12- and 20-cell maps,
but none beats a well set-up classical method. Classical SA reaches the certified optimum of the
200-cell map, while BF-DCQO in Fog of War ends 4.3 to 10.1 % above it. We claim no quantum
advantage.

## Start here

Everything meant to be looked at is in [`overview/`](overview/):

| file | what it is |
|---|---|
| [`overview/results_summary.pdf`](overview/results_summary.pdf) | **Results summary, 3 pages.** The model, the key findings, the answers to the challenge's three questions, why quantum, the simulators used, and the limits. Read this first. |
| [`overview/viewer.html`](overview/viewer.html) | **Interactive viewer.** Tab "Final: four methods" holds the comparison tables and figures. "Step through" replays each Fog of War run chunk by chunk on the hex map. "Other methods" covers everything tried before. To open it, serve the repository root (see below). |
| [`overview/challenge4_final.ipynb`](overview/challenge4_final.ipynb) | **Submitted notebook** (in Portuguese). QUBO, Ising Hamiltonian and CVaR-QAOA in PennyLane, then the final four-method comparison read from `results/final/`. |
| [`overview/fog_of_war_bfdcqo.gif`](overview/fog_of_war_bfdcqo.gif) | Fog of War on the 200-cell map with BF-DCQO solving each 20-cell chunk (Ket simulator, 31 chunks). |
| [`overview/fog_of_war_exact_chunks.gif`](overview/fog_of_war_exact_chunks.gif) | The same explorer with each chunk solved exactly (classical brute force): the reference for what the explorer itself can reach. |

To open the viewer, run this from the repository root, then go to
<http://localhost:8000/overview/viewer.html>:

```
python -m http.server
```

The figures on their own are in [`figures/final/`](figures/final/):

| file | what it shows |
|---|---|
| `f0_hamiltonian.png` | The QUBO, each term labelled |
| `f1_pershot.png` | P(optimum) and P(within budget) for each sample, all four methods, small, medium and the 20-cell chunks |
| `f2_large_map.png` | Gap to the certified optimum on the 200-cell map, for every run |
| `f3_duality.png` | Why a linear budget price can miss the optimum (medium map, every plan) |
| `f4_backends.png` | Time per circuit for Ket, Qiskit Aer and myQLM |
| `f5_maps.png` | Hex maps: certified optimum, BF-DCQO plan, SA plan |

![Fog of War with BF-DCQO on the 200-cell map](overview/fog_of_war_bfdcqo.gif)

## What we did

1. **Data.** We validated the organisers' three maps (12, 20 and 200 free cells) and built the
   cell graph and one shared objective from them (`src/prepare_data.py`).
2. **Model.** We wrote the problem as one QUBO (below). All parameters live in `src/config.py`.
3. **Exact references.** Enumerating every plan gives the optimum on small and medium. On the
   200-cell map, MILP certifies it: H\* = −1.888052, in 22 s with HiGHS and 4.4 s with Gurobi.
   Without these references, P(optimum) and the gaps could not be measured at all.
4. **Four methods, one scoring rule.** SA, QA, QAOA and BF-DCQO run on the same QUBO for each
   instance. Each plan is re-scored with the same function: the best sample within budget, by the
   true objective (`scripts/unified_score.py`).
5. **Full map.** No 200-qubit state can be simulated, so on the 200-cell map BF-DCQO runs inside
   Fog of War, with 20 cells per chunk. SA runs both on the whole map and on the chunks.
6. **Simulators.** We used three. Ket was the main one; Qiskit Aer and myQLM were cross-checks,
   myQLM because it is the closest to the LNCC machine. All three give the same states, with
   fidelity ≥ 0.9999997.

| method | what it is | where it runs | circuit size on the 20-cell map |
|---|---|---|---|
| SA | classical simulated annealing (`dwave-samplers`) | CPU | none |
| QA | quantum annealing, simulated as digitized annealing (50 steps) | Ket simulator (no D-Wave hardware) | 19,000 two-qubit gates × 1 circuit |
| QAOA | CVaR-QAOA, p = 3 | Ket simulator | 1,140 two-qubit gates × 120 circuits (training) |
| BF-DCQO | bias-field digitized counterdiabatic optimization | Ket simulator, Qiskit Aer, myQLM | 1,520 two-qubit gates × 10 circuits |

## What we found

Every number below comes from `results/final/`. The PDF tags each claim as measured, derived or
inferred.

- **The budget encoding matters more than the solver.** On the full map, the same SA ends 0.0 %
  or 161 % from the optimum, depending only on how the budget enters H.
- **The circuits find the optimum, but show no quantum advantage.** QA, QAOA and BF-DCQO all
  sample the exact optimum on small and medium, and none of them dominates. A well set-up
  classical solver does as well or better at every size.
- **Splitting the map into chunks costs little; the chunk solver costs most.** With every chunk
  solved exactly, Fog of War ends 0.75 % above H\*. With BF-DCQO solving the chunks, it ends 4.3
  to 10.1 % above.
- **This map is easy for classical methods.** Greedy ends 15 % above H\*. SA with the budget as a
  hard rule finds H\* in 9 of 10 seeds. MILP proves the optimum in 22 s.
- **Classical computing does three jobs here.** It certifies the optimum, it sets the bar to beat,
  and it holds the quantum part together: the Fog of War loop, the QAOA optimiser and the BF-DCQO
  bias updates.

## The model

$x_i = 1$ means "protect cell $i$". Every method minimises

$$H(x) = \underbrace{\sum_h \Big(1 - \frac{\sum_i a_{ih} x_i}{D_h}\Big)^2}_{\text{habitat term}}
\;\underbrace{-\;\beta \sum_{\langle i,j\rangle} x_i x_j}_{\text{connectivity term}}
\;\underbrace{-\;\gamma \sum_i p_i x_i}_{\text{reserve term}}
\;\underbrace{+\;\mu\,\frac{\sum_i c_i x_i}{B}}_{\text{budget term}}$$

- $a_{ih}$: hectares of habitat $h$ in cell $i$.
- $D_h$: hectares of habitat $h$ still missing.
- $p_i$: number of already protected neighbours of cell $i$.
- $c_i$: cost of cell $i$; $B$: the budget.
- Weights: $\beta = \gamma = 0.10$ on small and medium, $0.05$ on large, where $a_{ih}$ is capped
  at $D_h$.

In Fog of War, the budget term is the unbalanced penalty $-\lambda_1 g + \lambda_2 g^2$, with
$g = (B - \sum_i c_i x_i)/s$. It needs no extra qubits. Towns and mines are not variables.

## Fog of War (how the 200-cell map is solved)

The explorer loads the map in chunks, like a game loading its world:

1. Start at the existing reserves, with a plan rounded from the LP relaxation.
2. Grow a connected chunk of 20 cells by energy impact. 8 of the cells are already selected cells
   with the worst contribution, re-opened so the budget can move to better ones.
3. Build the chunk's QUBO, conditioned on the rest of the map: remaining habitat deficits and
   remaining budget.
4. Solve the chunk (BF-DCQO, or exact for the reference run). Accept the result if the
   whole-map H improves.
5. Repeat, and stop after 8 chunks in a row without improvement. While exploring, a chunk may
   spend at most what it already holds plus 50 % of the free money; a final fill pass then uses
   what is left.

Code: `src/fog_of_war_demo.py` (explorer, `--solver exact|bfdcqo|null`) and `scripts/fow_bfdcqo.py`.

## Repository map

| folder | what is in it |
|---|---|
| [`overview/`](overview/) | Results summary PDF, viewer, submitted notebook, GIFs (see "Start here"). |
| [`results/final/`](results/final/) | **The final comparison.** `summary.csv` (four methods: small, medium, chunks), `large_map.csv` (200-cell map), `instances.json` (optima), simulator timings, and [`OTHER_METHODS.md`](results/final/OTHER_METHODS.md), the index of every method tried before the final four. |
| [`results/unified/`](results/unified/) | **Independent audit** of every result file in the repo, recomputed against the same optima (by a teammate, from the `feat/visualizer` branch). Start with [`UNIFIED_REPORT.md`](results/unified/UNIFIED_REPORT.md). It agrees with `results/final/` on H\* for all three maps. It also lists side methods (null model, D-Wave QPU runs by teammates, notebook QAOA), which are not part of the final comparison. `inputs/` holds the teammates' solution files it reads. |
| `results/` (top level) | Raw outputs of the earlier runs (Fog of War exports `fow_*.json`, `cmp_*.csv`, `large_cmp_*.csv` and so on). The viewer reads them through `results/manifest.json`. |
| [`results/side/`](results/side/) | Two side tables: embedding the QUBO on D-Wave hardware (not run), and the teammates' earlier QPU runs. |
| [`figures/final/`](figures/final/) | The six figures of the final comparison. `figures/` above it has earlier figures (method diagram, explorer steps, energy landscape, first GIFs). |
| [`report/`](report/) | `make_summary.py`, which builds `overview/results_summary.pdf` from `results/final/`. |
| [`scripts/`](scripts/) | Run scripts. The final pipeline is listed under "Reproduce"; the rest are the earlier studies indexed in `OTHER_METHODS.md`. |
| [`src/`](src/) | `prepare_data.py` (validation, graph, objective), `config.py` (every parameter), `fog_of_war_demo.py` (explorer), `bf_dcqo.py` (project BF-DCQO in Ket), `classical_benchmarks.py` (greedy, MILP, MIQP, SA). |
| [`notebooks/`](notebooks/) | The teammates' two earlier PennyLane CVaR-QAOA notebooks, which the submitted notebook grew from. |
| [`habitat anneling/`](<habitat anneling/>) | The teammates' separate pipeline: hard-target QUBO, CP-SAT and D-Wave runs (own README, in Portuguese, English and Spanish). |
| [`data/amazon/`](data/amazon/) | The organisers' cells for small, medium and large, and `meta.json` for large. The small and medium `meta.json` (budget and targets) are not committed. |
| `reference/`, `tests/` | A Qiskit CVaR reference script; brute-force tests of BF-DCQO on real chunks. |
| [`STATE.md`](STATE.md) | The working log: every run, parameter and finding in order, with dates. |

## Reproduce

```
pip install -r requirements.txt
python src/prepare_data.py data/amazon/large
python -I scripts/unified_score.py        # one scorer; re-scores every plan, writes instances.json
python -I scripts/sa_dwave.py             # SA: small, medium, 20-cell chunks, whole map
python -I scripts/fow_bfdcqo.py 0 qiskit  # BF-DCQO in Fog of War on the 200-cell map (seeds 0-2)
python -I scripts/backend_qaoa.py <conserv_parent> <data>        # QAOA on Ket and Qiskit Aer
python -I scripts/backend_qaoa_eval.py <conserv_parent> <data>   # time per QAOA evaluation
python -I scripts/duality_check.py <conserv_parent> <data>       # no price mu reaches the optimum
python -I scripts/final_tables.py         # results/final/summary.csv, large_map.csv
python -I figures/final_figures.py        # figures/final/f0-f5
python -I report/make_summary.py          # overview/results_summary.pdf
python -I -X utf8 scripts/unify_results.py   # the audit in results/unified/
python scripts/make_manifest.py           # file list for the viewer
```

`unify_results.py` and `prepare_data.py` for small and medium need the organisers' `meta.json`
for those maps, which is not in the repo.

## No quantum hardware

We had no access to D-Wave or any other quantum hardware. QA, QAOA and BF-DCQO run as noiseless
state-vector simulations. That limits them to about 20 to 22 qubits, so on the 200-cell map they
only solve 20-cell pieces. SA runs on the CPU with `dwave-samplers`, a classical library. The D-Wave
QPU rows in `results/unified/` and `results/side/` are earlier runs by teammates and are not part
of the final comparison.

## References

- A. G. Cadavid, A. Dalal, A. Simen, E. Solano, N. N. Hegade, *Bias-field digitized counterdiabatic quantum optimization*, arXiv:2405.13898 (2024).
- S. V. Romero et al., *Bias-field digitized counterdiabatic quantum algorithm for higher-order binary optimization*, Communications Physics (2025), doi:10.1038/s42005-025-02270-3.
- J. A. Montañez-Barrera et al., *Unbalanced penalization: a new approach to encode inequality constraints of combinatorial problems for quantum optimization algorithms* (2023).
- Z. Zhou, Y. Du, X. Tian, D. Tao, *QAOA-in-QAOA: solving large-scale MaxCut problems on small quantum machines*, Phys. Rev. Applied 19, 024027 (2023).
- E. C. R. da Rosa, R. de Santiago, *Ket Quantum Programming*, J. Emerg. Technol. Comput. Syst. 18(1), 12 (2021), doi:10.1145/3474224.
- D-Wave Ocean `dwave-hybrid`: `EnergyImpactDecomposer`.
- Barkoutsos, P. K., Nannicini, G., Robert, A., Tavernelli, I., & Woerner, S. (2020). [Improving Variational Quantum Optimization using CVaR](https://doi.org/10.22331/q-2020-04-20-256). *Quantum*, **4**, 256.

## Data and attribution

Land cover is from **MapBiomas Collection 11 (2024)**, CC-BY-4.0. Cite Souza et al. (2020),
*Remote Sensing* 12(17), 2735, doi:10.3390/rs12172735.

Protected-area status comes from the World Database on Protected Areas (WDPA); the WDPA
geometries are not redistributed here. Cell costs are a proxy based on the share of pasture and
cropland, not real land prices.

## Team

<!-- Add team members -->

Rio Quantum Hack 2026: Quantum Computing and Sustainability, CBPF, Rio de Janeiro.
