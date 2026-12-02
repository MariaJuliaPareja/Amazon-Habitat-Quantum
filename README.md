# Amazon Habitat Quantum: Choosing Where to Protect Amazon Habitats

> 🚧 **Work in progress** — Rio Quantum Hack 2026, Challenge 4. Current state and first results: [`STATE.md`](STATE.md).

Benchmark of a trivial greedy baseline and four optimization approaches, one classical and three quantum, for selecting which cells of an Amazon landscape (around Boa Vista, Roraima) to protect under a fixed budget. The objectives are habitat-target coverage and connectivity to existing protected areas. Our main proposal explores the map chunk by chunk ("fog of war") and solves each chunk with bias-field digitized counterdiabatic quantum optimization (BF-DCQO) on the Ket platform.

## Final comparison (2 Dec 2026)

Four methods on the same QUBO per instance, scored by one rule (best sample within budget, by the true objective): simulated annealing (SA, `dwave-samplers`), quantum annealing (QA: D-Wave QPU on small and medium, digitized annealing in simulation), QAOA (CVaR, p = 3) and BF-DCQO. Results, figures and their reading: [`STATE.md`](STATE.md) section "Final comparison", `results/final/`, `figures/final/`, and the viewer (`python -m http.server` from the repo root, then open `/viewer/`, tab "Final: four methods"). No quantum advantage is claimed: on the full 200-cell map, classical SA with a suitable budget penalty reaches the certified optimum and BF-DCQO in Fog of War ends 4 to 10 % above it. Other methods tried earlier: `results/final/OTHER_METHODS.md`.

```
python -I scripts/unified_score.py        # one scorer; re-scores every plan, writes instances.json
python -I scripts/sa_dwave.py             # SA: small, medium, 20-cell subproblems, whole map
python -I scripts/qa_embedding.py         # QA: clique embedding on D-Wave graphs (no QPU call)
python -I scripts/fow_bfdcqo.py 0 qiskit  # BF-DCQO in Fog of War on the 200-cell map (seeds 0-2)
python -I scripts/backend_qaoa.py <conserv_parent> <data>   # QAOA on Ket and Qiskit Aer
python -I scripts/final_tables.py         # results/final/summary.csv, large_map.csv
python -I figures/final_figures.py        # figures/final/f1-f5
python scripts/make_manifest.py           # viewer file list
```

## The problem

The landscape is divided into hexagonal cells of ~36 km². Each cell has hectares of natural habitats (forest, flooded forest, wetland, grassland), a cost, and a status: free, already protected, or excluded (town or mine).

Goal: choose which free cells to protect, without exceeding the budget $B$, so that:

1. each habitat gets as close as possible to its protection target;
2. protected cells form connected blocks, attached to existing protected areas where possible.

These two goals pull against each other: coverage wants cells spread out, connectivity wants them together.

## Methods benchmarked

| # | Method | Type | Platform | Budget encoding |
|---|---|---|---|---|
| 0 | **Greedy** | Classical, trivial baseline | CPU | Hard check (stop when the next cell does not fit) |
| 1 | **Simulated annealing** | Classical baseline | CPU (`dwave-samplers`) | Penalty |
| 2 | **Quantum annealing (pure QPU)** | Quantum, analog | D-Wave QPU (`DWaveSampler`) | Penalty |
| 3 | **Fog-of-War BF-DCQO** *(main proposal)* | Quantum, gate-based, annealing-inspired | Ket (LNCC quantum simulator) | Penalty (unbalanced) |
| 4 | **Hybrid annealing** | Quantum-classical | D-Wave Leap hybrid CQM solver | Native constraint |

### Pure QPU vs hybrid (D-Wave)

| | Pure QPU (method 2) | Hybrid (method 4) |
|---|---|---|
| What runs | The whole QUBO is annealed on the quantum chip | Proprietary classical heuristics in the cloud, which send selected subproblems to the QPU |
| Input | QUBO / BQM only, so constraints must be penalties | CQM: objective + equality/inequality constraints |
| Size limit | Bounded by minor embedding: dense problems need chains of physical qubits (largest clique on Advantage/Pegasus ≈ 180) | Very large problems (far beyond our 200 cells) |
| What you control | `num_reads`, `annealing_time`, `chain_strength`, embedding | Mostly `time_limit` |
| Output | Many raw samples, chain-break statistics | A few best solutions |
| Transparency | Fully transparent: every sample comes from the QPU | Black box: the share of quantum work is unknown |
| Role in this benchmark | The "textbook" quantum annealing reference | Industrial state-of-the-art reference |

The greedy baseline picks the best cell one at a time (habitat contribution + adjacency, divided by cost) until the budget runs out. It ignores redundancy between cells and competition for the budget, which is exactly the failure the challenge warns about (*"the best set of cells is not the list of the best cells taken one by one"*). If it scores clearly worse than the other methods, that shows the problem is not trivial.

Because the hybrid solver handles the budget natively and adds classical compute, it is not a like-for-like comparison. We report it as the industrial reference.

### Fairness rules

- All methods share **the same objective** (coverage + connectivity), built once in `src/prepare_data.py`.
- Penalty-based methods use **the same penalty** and **the same number of samples**.
- Every result is evaluated with the **original objective**: real coverage, connectivity and budget feasibility, not Hamiltonian energy.
- Exact reference: brute force for `small` (12) and `medium` (20), MILP for `large` (200).

## Main proposal: Fog-of-War BF-DCQO

Instead of loading the whole map into one circuit, the algorithm explores it in chunks, like a video game loading its world:

1. **Spawn** at the existing protected areas, starting from an initial plan (LP-relaxation rounding).
2. **Discover**: pick where the next chunk goes (see below).
3. **Load** a connected chunk of ≤ 20 cells as qubits: 12 new cells from the frontier plus 8 **swap cells**, i.e. already-protected cells with the worst $\Delta$, re-opened so the budget can move from early picks to better ones.
4. **Build** the chunk Hamiltonian, conditioned on the rest of the map through a small "HUD" of global quantities: remaining habitat deficits $D_h^{\text{rest}}$ and remaining budget $B^{\text{rest}}$.
5. **Solve** with BF-DCQO, warm-started from the current plan as the initial bias field. Each iteration runs a digitized counterdiabatic circuit, samples it, and updates $h_i^b = \langle Z_i \rangle$. No classical parameter optimization is needed.
6. **Accept** the best feasible sample if it improves the global objective, then freeze the chunk interior and keep its border open for the next chunk.

**Budget cap.** During exploration a chunk may spend at most what it already holds plus 50 % of the money still free. Early chunks can't burn the whole budget before most of the map is visible. When exploration stalls, a final **fill** pass runs without the cap to use what's left.

### Discover strategy: the explorer guides, the quantum solver decides

A fixed greedy score ignores interactions between cells (redundant habitats, adjacency, shared budget), so the greedy is kept only as a baseline. The discover step still grows chunks best-first, but its priority comes from the full Hamiltonian, and it only chooses which cells **enter the chunk**. Which cells get **protected** is decided by BF-DCQO.

- **Where it is uncertain:** seed chunks at cells whose decision is not settled. These are fractional values in the LP relaxation, or $|\langle Z_i \rangle| \approx 0$ in the previous BF-DCQO run. Quantum effort goes where the decision is hard.
- **Grow by energy impact:** expand the chunk with **priority-first search** over the hex graph, adding the boundary cell whose flip changes the energy the most. Chunks stay connected and focus on the cells that matter (as in D-Wave's `EnergyImpactDecomposer`, `traversal="pfs"`).
- **Avoid loops:** keep a tabu memory of recently optimized chunks (swap cells are not tabu, so they can be revisited).

### Hamiltonian

Binary variable $x_i = 1$ if cell $i$ is protected.

$$H = \underbrace{\sum_h w_h\Big(1 - \tfrac{1}{D_h}\sum_i a_{ih}x_i\Big)^2}_{\text{habitat coverage}} \;\underbrace{-\;\beta\sum_{(i,j)\in E} x_i x_j \;-\; \gamma\sum_i p_i x_i}_{\text{connectivity}} \;+\; \underbrace{H_{\text{budget}}}_{\sum_i c_i x_i \le B}$$

- $a_{ih}$: hectares of habitat $h$ in cell $i$ (clipped to the remaining deficit)
- $p_i$: number of protected or frozen-selected neighbours of cell $i$
- Mapped to Ising with $x_i = (1 - Z_i)/2$

### Qubit limit (≤ 30 qubits)

Statevector simulation needs 16 MB at 20 qubits, 0.5 GB at 25 and 16 GB at 30. Chunks are kept at **≤ 20–22 cells**, and the budget uses unbalanced penalization, which adds no extra qubits.

| | small (12) | medium (20) | large (200) |
|---|---|---|---|
| Greedy | full | full | full |
| Simulated annealing | full | full | full + chunked |
| Pure QPU | full | full | chunked (dense 200-node QUBO exceeds clique embedding) |
| Fog-of-War BF-DCQO | full + chunked | full + chunked | chunked |
| Hybrid CQM | full | full | full |

## Data preparation

```bash
python src/prepare_data.py data/amazon/small
```

For each instance it writes to `data/processed/<instance>/`:

| File | Content |
|---|---|
| `cells_clean.csv` | Validated cells, qubit index, number of protected neighbours |
| `graph.json` | Free-cell graph: free–free edges and protected neighbours |
| `summary.md` | Counts, costs, habitat totals, budget/targets, validation report |
| `map.png` | Hex map of the instance |
| `problem.npz` | Shared objective (`Q`, `offset`) with costs and budget kept **separate**, so each method encodes the budget its own way (requires `meta.json`) |

Validation checks: unique ids, valid status, positive costs, habitat area ≤ cell area, neighbours inside the instance, symmetric adjacency, at most 6 neighbours per hexagon.

## Metrics

Objective value, approximation ratio, % of feasible samples, probability of sampling the optimum, coverage per habitat, number of connected blocks, runtime, and resources (qubits, circuit depth and CNOT count for gate-based methods; QPU access time and chain breaks for D-Wave).

## Repository structure

```
.
├── data/
│   ├── amazon/{small,medium,large}/   # cells.csv + meta.json (challenge data)
│   └── processed/                     # output of prepare_data.py
├── src/
│   ├── prepare_data.py       # validation, graph, shared QUBO objective
│   ├── greedy.py             # trivial baseline
│   ├── simulated_annealing.py
│   ├── dwave_qpu.py          # pure quantum annealing
│   ├── dwave_hybrid.py       # Leap hybrid CQM
│   ├── fog_of_war_demo.py    # discover, chunk loading, HUD, GIF (--solver exact|bfdcqo)
│   ├── bf_dcqo.py            # BF-DCQO circuits in Ket + fog-of-war hook
│   └── evaluate.py           # common metrics and brute-force / MILP reference
├── notebooks/
├── results/                  # not yet available
└── README.md
```

## Roadmap

- [x] Data validation and preprocessing (`small`, `medium`, `large`)
- [x] Official `meta.json` for `large`
- [x] `meta.json` for `small` and `medium` (official files, see `STATE.md`)
- [x] Brute-force reference on `small` and `medium` (`STATE.md` section 3)
- [x] Per-shot comparison of quantum methods vs classical SA on `small` and `medium` (`results/`, `STATE.md`)
- [ ] Greedy baseline
- [ ] Simulated annealing baseline
- [ ] D-Wave pure QPU runs
- [ ] D-Wave hybrid CQM runs
- [x] BF-DCQO in Ket (`src/bf_dcqo.py`): first-order CD term with exact variational $\alpha(\lambda)$, impulse regime, bias-field updates, budget by unbalanced penalty
- [x] BF-DCQO vs brute force on real `large` chunks (`tests/test_bf_dcqo.py`): exact optimum in 5/6 (warm start) and 6/6 (cold start) chunks of 12–20 qubits; at 20 qubits, uniform random sampling with the same shots misses it
- [x] Full Fog-of-War with BF-DCQO on `large` (simulator): H = −1.768 vs −1.874 with exact chunk solves (`figures/fog_of_war_large_bfdcqo.gif`)
- [ ] Run on LNCC and tune BF-DCQO (iterations, shots, Trotter steps) to close the gap
- [x] Fog-of-War discover (energy-impact PFS, swap cells, budget cap, fill pass)
- [ ] Full vs chunked comparison on `small` and `medium`
- [ ] Scale to `large`
- [ ] Sweep $\beta$ (coverage vs. connectivity trade-off)
- [x] "Fog of war" animation on `large` (`src/fog_of_war_demo.py`, official meta, chunk 20, swap 8, cap 50 % + fill). Exact chunk solve reaches H = −1.874 vs global SA −1.874/−1.888

## Setup

```bash
git clone <repo-url>
cd amazon-habitat-quantum
pip install -r requirements.txt
```

## References

- A. G. Cadavid, A. Dalal, A. Simen, E. Solano, N. N. Hegade, *Bias-field digitized counterdiabatic quantum optimization*, arXiv:2405.13898 (2024).
- S. V. Romero et al., *Bias-field digitized counterdiabatic quantum algorithm for higher-order binary optimization*, Communications Physics (2025), doi:10.1038/s42005-025-02270-3.
- Z. Zhou, Y. Du, X. Tian, D. Tao, *QAOA-in-QAOA: solving large-scale MaxCut problems on small quantum machines*, Phys. Rev. Applied 19, 024027 (2023).
- E. C. R. da Rosa, R. de Santiago, *Ket Quantum Programming*, J. Emerg. Technol. Comput. Syst. 18(1), 12 (2021), doi:10.1145/3474224.
- D-Wave Ocean `dwave-hybrid`: `EnergyImpactDecomposer`; Leap hybrid CQM solver documentation.
- J. A. Montañez-Barrera et al., *Unbalanced penalization: a new approach to encode inequality constraints of combinatorial problems for quantum optimization algorithms* (2023).

## Data and attribution

Land cover from **MapBiomas Collection 11 (2024)**, CC-BY-4.0. Cite: Souza et al. (2020), *Remote Sensing* 12(17), 2735, doi:10.3390/rs12172735.

Protected-area status derived from the World Database on Protected Areas (WDPA); WDPA geometries are not redistributed here. Cell costs are a proxy based on pasture/cropland share, not real land prices.

## Team

<!-- Add team members -->

Rio Quantum Hack 2026 — Quantum Computing and Sustainability, CBPF, Rio de Janeiro.
