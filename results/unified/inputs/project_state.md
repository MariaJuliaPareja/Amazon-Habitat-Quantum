# Amazon Habitat Quantum (Challenge 4): state on 2026-12-01

## The problem
Choose which free cells to protect, within a budget B, to cover habitat targets and connect to existing reserves. Sizes: small (12 cells), medium (20), large (200). We minimise

H = habitat shortfall - β (links between chosen cells) - γ (links to reserves) + μ (cost / B)

The weights are β = γ = 0.10 on small and medium but 0.05 on large, so H is not comparable across sizes. The budget is checked on each sample. All settings are in `src/config.py`.

## What is built
- **BF-DCQO** (quantum, simulated), in two versions: the toolkit one and the project one used in the large-map runs.
- **Ket SA** (Ket's own classical annealer) as the main classical comparison.
- **Fog of War**: solves the large map in chunks of 20 cells.
- **Backends**: Ket, Qiskit and myQLM (not LNCC). Same distributions up to rounding; only speed differs.
- Classical SA and quantum annealing are placeholders for teammates (earlier classical SA results exist).

## Main results (per shot: chance that one sample is good)
"Near" = within budget and within 1 % of the best H. On small and medium only the optimum itself
is that close, so "near" equals "optimum" there (rule corrected on 2026-12-01).

| medium, 20 cells | optimum |
|---|---|
| Classical SA, budget enforced | 0.009 |
| BF-DCQO, all iterations | 0.00053 |
| Ket SA, tuned (56 runs) | 0 |
| Uniform random | 0.00000095 |

- **Small:** Ket SA never hits the optimum; it returns a plan about 6 % worse in H.
- **Why exact optima are missed:** pricing the budget with μ makes a different plan the cheapest one (a "duality gap").
- **Size and budget sweep (12 to 20 cells):** without a gap, Ket SA did at least as well as BF-DCQO in 10 of 10 cases. With a gap, BF-DCQO hit the optimum more often in 8 of 10, though often rarely.
- **Large chunks (20 cells each, median of 7):** pooled BF-DCQO hits the exact optimum slightly more often than classical SA (0.0026 against 0.0022); SA is ahead within 1 % (0.0045 against 0.0026). SA here is untuned. Ket SA got near-optimal samples on only 1 of the 7 chunks that change the plan (56 runs, so rare hits can be missed).
- **Large map, final H (lower is better):** classical SA on the whole map -1.860 (mean of 5; best -1.888), exact chunks -1.874, null model (no circuit) -1.830, project BF-DCQO -1.819, toolkit BF-DCQO -1.749 (6 runs), Ket SA chunks -1.449 (2 runs).
- **Alternative Hamiltonian (slack qubits):** not adopted. Its penalty is thousands of times the objective, and on medium its minimum is the wrong plan with 3 or 5 slack qubits.

## What we can honestly say
- **No quantum advantage claim.** On small and medium, classical SA with the budget enforced finds the optimum far more often than any quantum method.
- The project BF-DCQO and its no-circuit null model give the same plan quality on the large map.
- The large-map quality comes from the loop (warm start, chunk choice, updates), not the circuit.
- **Literature (abstracts, 2026-12-01):** no source predicts an advantage for this problem class at any size; every scaling claim found is on a hand-picked problem and has a rebuttal or a close classical competitor. Exact integer programming is the standard for reserve selection.

## Open
1. Large uses beta = gamma = 0.05, small and medium 0.10 (stated; rerun not done).
2. Classical SA and quantum annealing from teammates (placeholders).
3. Section 5 is in a notebook copy, not yet in the team Colab (view-only for Kevin).
4. Not done, stated as limits: exact optimum of the 200-cell map, Ket SA on all 200 cells at once, LNCC and D-Wave runs.

Code: branch `kevin`, commit `9258bb7` (`STATE.md` has everything). The organisers' small and medium data are kept out of the repository for privacy.
