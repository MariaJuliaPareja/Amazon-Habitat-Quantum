# OLP run: Ket vs QLM (myQLM) vs Qiskit, BF-DCQO and SA on Ch4

Written automatically 2026-12-01 00:22 UTC from the OLP run results. QLM is Eviden's myQLM (CLinalg simulator) on the OLP, not Qaptiva at LNCC. All quantum runs are classical state-vector simulations. Same circuit (qhack.bfdcqo.trotter_terms) and same loop (qhack.bfdcqo.bf_loop) on every backend.

## 1. Same circuit on three simulators (time per BF-DCQO state, fidelity vs Ket)

| case | n | ket | qiskit | qlm |
|---|---|---|---|---|
| small | 12 | 0.168 | 0.133 | 0.844 |
| medium sub | 16 | 0.478 | 0.458 | 5.629 |
| medium | 20 | 9.322 | 4.756 | 18.876 |
| large chunk | 22 | 39.193 | 23.094 | 73.822 |

Lowest fidelity vs Ket: 0.9999997201

## 2. Small (12) and medium (20): per-shot quality (mean over seeds)

| tier | solver | p_opt | p_near | p_feas | seconds |
|---|---|---|---|---|---|
| medium | BF-DCQO [ket] | 3.92e-04 | 1.23e-01 | 3.63e-01 | 104.7 |
| medium | BF-DCQO [qiskit] | 3.16e-04 | 1.23e-01 | 3.63e-01 | 56.9 |
| medium | BF-DCQO [qlm] | 3.16e-04 | 1.23e-01 | 3.63e-01 | 208.2 |
| medium | SA, budget enforced (10k restarts) | 7.90e-03 | 1.87e-02 | 1.00e+00 | 0.5 |
| small | BF-DCQO [ket] | 1.05e-03 | 3.34e-01 | 4.78e-01 | 1.7 |
| small | BF-DCQO [qiskit] | 1.05e-03 | 3.34e-01 | 4.78e-01 | 1.6 |
| small | BF-DCQO [qlm] | 1.05e-03 | 3.34e-01 | 4.78e-01 | 8.1 |
| small | SA, budget enforced (10k restarts) | 5.38e-02 | 7.34e-02 | 1.00e+00 | 0.1 |

## 3. Large (200): Fog of War with toolkit BF-DCQO chunks per backend

| solver | run | H | coverage_term | connectivity_term | isolated_blocks | cells | budget_used | chunks | seconds |
|---|---|---|---|---|---|---|---|---|---|
| BF-DCQO toolkit [qiskit] | 0 | -1.79405 | 0.55595 | -2.35 | 2 | 18 | 0.997 | 40 | 1295.0 |
| BF-DCQO toolkit [ket] | 0 | -1.80735 | 0.54265 | -2.35 | 1 | 18 | 0.9891 | 31 | 1435.1 |
| BF-DCQO toolkit [qlm] | 0 | -1.79405 | 0.55595 | -2.35 | 2 | 18 | 0.997 | 40 | 3793.6 |
| BF-DCQO toolkit [qiskit] | 1 | -1.69708 | 0.50292 | -2.2 | 2 | 18 | 0.9975 | 42 | 820.4 |
| BF-DCQO toolkit [ket] | 1 | -1.70432 | 0.49568 | -2.2 | 1 | 18 | 0.9988 | 36 | 1631.5 |
| BF-DCQO toolkit [qlm] | 1 | -1.69708 | 0.50292 | -2.2 | 2 | 18 | 0.9975 | 42 | 4343.8 |

Reference (laptop, results/large_benchmark.csv): SA whole map mean -1.860 (best -1.8881), exact chunks -1.8738, null model mean -1.830, project BF-DCQO mean -1.819.
