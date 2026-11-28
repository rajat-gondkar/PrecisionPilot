| gpu | batch_size | budget_pp | latency_model | budget_kind | method | val_acc | drop_pp | est_latency_ms | speedup | gap_pct | gap_std | n_evals | feasible_rate | config | model_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t4 | 1 | 0.10 | additive | supplementary | All-FP16 | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.10 | additive | supplementary | All-INT8 | 96.20 | 0.30 | 0.68 | 0.79 | 27.23 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.10 | additive | supplementary | Greedy, stop at first violation | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.10 | additive | supplementary | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.10 | additive | supplementary | Greedy + local search | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.10 | additive | supplementary | Context-aware greedy (ours) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.10 | additive | supplementary | Random search (same evals) | 96.49 | 0.01 | 0.57 | 0.93 | 7.28 | 2.27 | 11.00 | 1.00 | (varies) | 18.43 |
| t4 | 1 | 0.10 | additive | supplementary | Exhaustive (optimum) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 1024.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.10 | context | supplementary | All-FP16 | 96.50 | 0.00 | 0.70 | 1.00 | 30.75 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.10 | context | supplementary | All-INT8 | 96.20 | 0.30 | 0.60 | 1.16 | 13.07 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.10 | context | supplementary | Greedy, stop at first violation | 96.50 | 0.00 | 0.65 | 1.08 | 21.10 |  | 12.00 | 1.00 | 1010000000 | 22.27 |
| t4 | 1 | 0.10 | context | supplementary | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 0.65 | 1.08 | 21.10 |  | 12.00 | 1.00 | 1010000000 | 22.27 |
| t4 | 1 | 0.10 | context | supplementary | Greedy + local search | 96.40 | 0.10 | 0.58 | 1.21 | 7.96 |  | 14.00 | 1.00 | 1011100000 | 21.75 |
| t4 | 1 | 0.10 | context | supplementary | Context-aware greedy (ours) | 96.40 | 0.10 | 0.53 | 1.31 | 0.00 |  | 16.00 | 1.00 | 1011100110 | 13.35 |
| t4 | 1 | 0.10 | context | supplementary | Random search (same evals) | 96.52 | -0.02 | 0.65 | 1.08 | 21.42 | 9.78 | 12.00 | 1.00 | (varies) | 13.27 |
| t4 | 1 | 0.10 | context | supplementary | Exhaustive (optimum) | 96.40 | 0.10 | 0.53 | 1.31 | 0.00 |  | 1024.00 | 1.00 | 1011100110 | 13.35 |
| t4 | 1 | 0.20 | additive | supplementary | All-FP16 | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.20 | additive | supplementary | All-INT8 | 96.20 | 0.30 | 0.68 | 0.79 | 27.23 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.20 | additive | supplementary | Greedy, stop at first violation | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.20 | additive | supplementary | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.20 | additive | supplementary | Greedy + local search | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.20 | additive | supplementary | Context-aware greedy (ours) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.20 | additive | supplementary | Random search (same evals) | 96.47 | 0.02 | 0.57 | 0.93 | 7.16 | 2.16 | 11.00 | 1.00 | (varies) | 18.55 |
| t4 | 1 | 0.20 | additive | supplementary | Exhaustive (optimum) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 1024.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.20 | context | supplementary | All-FP16 | 96.50 | 0.00 | 0.70 | 1.00 | 33.06 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.20 | context | supplementary | All-INT8 | 96.20 | 0.30 | 0.60 | 1.16 | 15.06 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.20 | context | supplementary | Greedy, stop at first violation | 96.50 | 0.00 | 0.65 | 1.08 | 23.24 |  | 12.00 | 1.00 | 1010000000 | 22.27 |
| t4 | 1 | 0.20 | context | supplementary | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 0.65 | 1.08 | 23.24 |  | 12.00 | 1.00 | 1010000000 | 22.27 |
| t4 | 1 | 0.20 | context | supplementary | Greedy + local search | 96.40 | 0.10 | 0.58 | 1.21 | 9.86 |  | 14.00 | 1.00 | 1011100000 | 21.75 |
| t4 | 1 | 0.20 | context | supplementary | Context-aware greedy (ours) | 96.30 | 0.20 | 0.52 | 1.33 | 0.00 |  | 16.00 | 1.00 | 1011111110 | 11.26 |
| t4 | 1 | 0.20 | context | supplementary | Random search (same evals) | 96.48 | 0.01 | 0.64 | 1.09 | 22.45 | 10.32 | 12.00 | 1.00 | (varies) | 13.13 |
| t4 | 1 | 0.20 | context | supplementary | Exhaustive (optimum) | 96.30 | 0.20 | 0.52 | 1.33 | 0.00 |  | 1024.00 | 1.00 | 1011111110 | 11.26 |
| t4 | 1 | 0.30 | additive | supplementary | All-FP16 | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.30 | additive | supplementary | All-INT8 | 96.20 | 0.30 | 0.68 | 0.79 | 27.23 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.30 | additive | supplementary | Greedy, stop at first violation | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.30 | additive | supplementary | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.30 | additive | supplementary | Greedy + local search | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.30 | additive | supplementary | Context-aware greedy (ours) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.30 | additive | supplementary | Random search (same evals) | 96.45 | 0.05 | 0.57 | 0.94 | 6.92 | 1.75 | 11.00 | 1.00 | (varies) | 19.22 |
| t4 | 1 | 0.30 | additive | supplementary | Exhaustive (optimum) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 1024.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.30 | context | supplementary | All-FP16 | 96.50 | 0.00 | 0.70 | 1.00 | 33.06 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.30 | context | supplementary | All-INT8 | 96.20 | 0.30 | 0.60 | 1.16 | 15.06 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.30 | context | supplementary | Greedy, stop at first violation | 96.50 | 0.00 | 0.65 | 1.08 | 23.24 |  | 12.00 | 1.00 | 1010000000 | 22.27 |
| t4 | 1 | 0.30 | context | supplementary | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 0.65 | 1.08 | 23.24 |  | 12.00 | 1.00 | 1010000000 | 22.27 |
| t4 | 1 | 0.30 | context | supplementary | Greedy + local search | 96.40 | 0.10 | 0.58 | 1.21 | 9.86 |  | 14.00 | 1.00 | 1011100000 | 21.75 |
| t4 | 1 | 0.30 | context | supplementary | Context-aware greedy (ours) | 96.30 | 0.20 | 0.52 | 1.33 | 0.00 |  | 16.00 | 1.00 | 1011111110 | 11.26 |
| t4 | 1 | 0.30 | context | supplementary | Random search (same evals) | 96.41 | 0.08 | 0.63 | 1.11 | 20.06 | 8.91 | 12.00 | 1.00 | (varies) | 12.84 |
| t4 | 1 | 0.30 | context | supplementary | Exhaustive (optimum) | 96.30 | 0.20 | 0.52 | 1.33 | 0.00 |  | 1024.00 | 1.00 | 1011111110 | 11.26 |
| t4 | 1 | 0.50 | additive | pre-registered | All-FP16 | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.50 | additive | pre-registered | All-INT8 | 96.20 | 0.30 | 0.68 | 0.79 | 27.23 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.50 | additive | pre-registered | Greedy, stop at first violation | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.50 | additive | pre-registered | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.50 | additive | pre-registered | Greedy + local search | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.50 | additive | pre-registered | Context-aware greedy (ours) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.50 | additive | pre-registered | Random search (same evals) | 96.45 | 0.05 | 0.57 | 0.94 | 6.92 | 1.75 | 11.00 | 1.00 | (varies) | 19.22 |
| t4 | 1 | 0.50 | additive | pre-registered | Exhaustive (optimum) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 1024.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.50 | context | pre-registered | All-FP16 | 96.50 | 0.00 | 0.70 | 1.00 | 33.06 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.50 | context | pre-registered | All-INT8 | 96.20 | 0.30 | 0.60 | 1.16 | 15.06 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.50 | context | pre-registered | Greedy, stop at first violation | 96.50 | 0.00 | 0.65 | 1.08 | 23.24 |  | 12.00 | 1.00 | 1010000000 | 22.27 |
| t4 | 1 | 0.50 | context | pre-registered | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 0.65 | 1.08 | 23.24 |  | 12.00 | 1.00 | 1010000000 | 22.27 |
| t4 | 1 | 0.50 | context | pre-registered | Greedy + local search | 96.40 | 0.10 | 0.58 | 1.21 | 9.86 |  | 14.00 | 1.00 | 1011100000 | 21.75 |
| t4 | 1 | 0.50 | context | pre-registered | Context-aware greedy (ours) | 96.30 | 0.20 | 0.52 | 1.33 | 0.00 |  | 16.00 | 1.00 | 1011111110 | 11.26 |
| t4 | 1 | 0.50 | context | pre-registered | Random search (same evals) | 96.39 | 0.11 | 0.62 | 1.13 | 18.70 | 8.66 | 12.00 | 1.00 | (varies) | 12.76 |
| t4 | 1 | 0.50 | context | pre-registered | Exhaustive (optimum) | 96.30 | 0.20 | 0.52 | 1.33 | 0.00 |  | 1024.00 | 1.00 | 1011111110 | 11.26 |
| t4 | 1 | 1.00 | additive | pre-registered | All-FP16 | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 1.00 | additive | pre-registered | All-INT8 | 96.20 | 0.30 | 0.68 | 0.79 | 27.23 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 1.00 | additive | pre-registered | Greedy, stop at first violation | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 1.00 | additive | pre-registered | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 1.00 | additive | pre-registered | Greedy + local search | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 1.00 | additive | pre-registered | Context-aware greedy (ours) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 1.00 | additive | pre-registered | Random search (same evals) | 96.45 | 0.05 | 0.57 | 0.94 | 6.92 | 1.75 | 11.00 | 1.00 | (varies) | 19.22 |
| t4 | 1 | 1.00 | additive | pre-registered | Exhaustive (optimum) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 1024.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 1.00 | context | pre-registered | All-FP16 | 96.50 | 0.00 | 0.70 | 1.00 | 33.06 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 1.00 | context | pre-registered | All-INT8 | 96.20 | 0.30 | 0.60 | 1.16 | 15.06 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 1.00 | context | pre-registered | Greedy, stop at first violation | 96.50 | 0.00 | 0.65 | 1.08 | 23.24 |  | 12.00 | 1.00 | 1010000000 | 22.27 |
| t4 | 1 | 1.00 | context | pre-registered | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 0.65 | 1.08 | 23.24 |  | 12.00 | 1.00 | 1010000000 | 22.27 |
| t4 | 1 | 1.00 | context | pre-registered | Greedy + local search | 96.40 | 0.10 | 0.58 | 1.21 | 9.86 |  | 14.00 | 1.00 | 1011100000 | 21.75 |
| t4 | 1 | 1.00 | context | pre-registered | Context-aware greedy (ours) | 96.30 | 0.20 | 0.52 | 1.33 | 0.00 |  | 16.00 | 1.00 | 1011111110 | 11.26 |
| t4 | 1 | 1.00 | context | pre-registered | Random search (same evals) | 96.39 | 0.11 | 0.62 | 1.13 | 18.70 | 8.66 | 12.00 | 1.00 | (varies) | 12.76 |
| t4 | 1 | 1.00 | context | pre-registered | Exhaustive (optimum) | 96.30 | 0.20 | 0.52 | 1.33 | 0.00 |  | 1024.00 | 1.00 | 1011111110 | 11.26 |
| t4 | 1 | 2.00 | additive | pre-registered | All-FP16 | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 2.00 | additive | pre-registered | All-INT8 | 96.20 | 0.30 | 0.68 | 0.79 | 27.23 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 2.00 | additive | pre-registered | Greedy, stop at first violation | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 2.00 | additive | pre-registered | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 2.00 | additive | pre-registered | Greedy + local search | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 2.00 | additive | pre-registered | Context-aware greedy (ours) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 2.00 | additive | pre-registered | Random search (same evals) | 96.45 | 0.05 | 0.57 | 0.94 | 6.92 | 1.75 | 11.00 | 1.00 | (varies) | 19.22 |
| t4 | 1 | 2.00 | additive | pre-registered | Exhaustive (optimum) | 96.50 | 0.00 | 0.54 | 1.00 | 0.00 |  | 1024.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 2.00 | context | pre-registered | All-FP16 | 96.50 | 0.00 | 0.70 | 1.00 | 33.06 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 2.00 | context | pre-registered | All-INT8 | 96.20 | 0.30 | 0.60 | 1.16 | 15.06 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 2.00 | context | pre-registered | Greedy, stop at first violation | 96.50 | 0.00 | 0.65 | 1.08 | 23.24 |  | 12.00 | 1.00 | 1010000000 | 22.27 |
| t4 | 1 | 2.00 | context | pre-registered | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 0.65 | 1.08 | 23.24 |  | 12.00 | 1.00 | 1010000000 | 22.27 |
| t4 | 1 | 2.00 | context | pre-registered | Greedy + local search | 96.40 | 0.10 | 0.58 | 1.21 | 9.86 |  | 14.00 | 1.00 | 1011100000 | 21.75 |
| t4 | 1 | 2.00 | context | pre-registered | Context-aware greedy (ours) | 96.30 | 0.20 | 0.52 | 1.33 | 0.00 |  | 16.00 | 1.00 | 1011111110 | 11.26 |
| t4 | 1 | 2.00 | context | pre-registered | Random search (same evals) | 96.39 | 0.11 | 0.62 | 1.13 | 18.70 | 8.66 | 12.00 | 1.00 | (varies) | 12.76 |
| t4 | 1 | 2.00 | context | pre-registered | Exhaustive (optimum) | 96.30 | 0.20 | 0.52 | 1.33 | 0.00 |  | 1024.00 | 1.00 | 1011111110 | 11.26 |
| t4 | 8 | 0.10 | additive | supplementary | All-FP16 | 96.50 | 0.00 | 1.65 | 1.00 | 15.62 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.10 | additive | supplementary | All-INT8 | 96.20 | 0.30 | 1.49 | 1.11 | 4.58 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.10 | additive | supplementary | Greedy, stop at first violation | 96.50 | 0.00 | 1.43 | 1.15 | 0.35 |  | 18.00 | 1.00 | 0011111110 | 11.27 |
| t4 | 8 | 0.10 | additive | supplementary | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 1.43 | 1.15 | 0.35 |  | 18.00 | 1.00 | 0011111110 | 11.27 |
| t4 | 8 | 0.10 | additive | supplementary | Greedy + local search | 96.40 | 0.10 | 1.43 | 1.16 | 0.00 |  | 21.00 | 1.00 | 0111111100 | 15.91 |
| t4 | 8 | 0.10 | additive | supplementary | Context-aware greedy (ours) | 96.50 | 0.00 | 1.43 | 1.15 | 0.35 |  | 18.00 | 1.00 | 0011111110 | 11.27 |
| t4 | 8 | 0.10 | additive | supplementary | Random search (same evals) | 96.52 | -0.01 | 1.50 | 1.10 | 4.93 | 1.88 | 18.00 | 1.00 | (varies) | 16.40 |
| t4 | 8 | 0.10 | additive | supplementary | Exhaustive (optimum) | 96.40 | 0.10 | 1.43 | 1.16 | 0.00 |  | 1024.00 | 1.00 | 0111111100 | 15.91 |
| t4 | 8 | 0.10 | context | supplementary | All-FP16 | 96.50 | 0.00 | 2.04 | 1.00 | 47.23 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.10 | context | supplementary | All-INT8 | 96.20 | 0.30 | 0.98 | 2.09 | -29.63 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.10 | context | supplementary | Greedy, stop at first violation | 96.70 | -0.20 | 1.56 | 1.31 | 12.32 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 8 | 0.10 | context | supplementary | Sensitivity-guided greedy (ours) | 96.70 | -0.20 | 1.56 | 1.31 | 12.32 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 8 | 0.10 | context | supplementary | Greedy + local search | 96.50 | 0.00 | 1.39 | 1.47 | 0.00 |  | 20.00 | 1.00 | 0011111111 | 11.26 |
| t4 | 8 | 0.10 | context | supplementary | Context-aware greedy (ours) | 96.50 | 0.00 | 1.39 | 1.47 | 0.00 |  | 20.00 | 1.00 | 0011111111 | 11.26 |
| t4 | 8 | 0.10 | context | supplementary | Random search (same evals) | 96.49 | 0.01 | 1.63 | 1.25 | 17.82 | 6.09 | 17.00 | 1.00 | (varies) | 16.07 |
| t4 | 8 | 0.10 | context | supplementary | Exhaustive (optimum) | 96.50 | 0.00 | 1.39 | 1.47 | 0.00 |  | 1024.00 | 1.00 | 0011111111 | 11.26 |
| t4 | 8 | 0.20 | additive | supplementary | All-FP16 | 96.50 | 0.00 | 1.65 | 1.00 | 18.11 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.20 | additive | supplementary | All-INT8 | 96.20 | 0.30 | 1.49 | 1.11 | 6.83 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.20 | additive | supplementary | Greedy, stop at first violation | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.20 | additive | supplementary | Sensitivity-guided greedy (ours) | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.20 | additive | supplementary | Greedy + local search | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.20 | additive | supplementary | Context-aware greedy (ours) | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.20 | additive | supplementary | Random search (same evals) | 96.43 | 0.07 | 1.48 | 1.11 | 5.99 | 2.35 | 18.00 | 1.00 | (varies) | 16.32 |
| t4 | 8 | 0.20 | additive | supplementary | Exhaustive (optimum) | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.20 | context | supplementary | All-FP16 | 96.50 | 0.00 | 2.04 | 1.00 | 62.20 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.20 | context | supplementary | All-INT8 | 96.20 | 0.30 | 0.98 | 2.09 | -22.48 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.20 | context | supplementary | Greedy, stop at first violation | 96.70 | -0.20 | 1.56 | 1.31 | 23.74 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 8 | 0.20 | context | supplementary | Sensitivity-guided greedy (ours) | 96.70 | -0.20 | 1.56 | 1.31 | 23.74 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 8 | 0.20 | context | supplementary | Greedy + local search | 96.30 | 0.20 | 1.28 | 1.59 | 1.75 |  | 28.00 | 1.00 | 0111111111 | 11.19 |
| t4 | 8 | 0.20 | context | supplementary | Context-aware greedy (ours) | 96.30 | 0.20 | 1.28 | 1.59 | 1.75 |  | 20.00 | 1.00 | 0111111111 | 11.19 |
| t4 | 8 | 0.20 | context | supplementary | Random search (same evals) | 96.40 | 0.10 | 1.57 | 1.31 | 24.76 | 8.28 | 17.00 | 1.00 | (varies) | 15.57 |
| t4 | 8 | 0.20 | context | supplementary | Exhaustive (optimum) | 96.30 | 0.20 | 1.26 | 1.62 | 0.00 |  | 1024.00 | 1.00 | 1111101011 | 15.77 |
| t4 | 8 | 0.30 | additive | supplementary | All-FP16 | 96.50 | 0.00 | 1.65 | 1.00 | 18.11 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.30 | additive | supplementary | All-INT8 | 96.20 | 0.30 | 1.49 | 1.11 | 6.83 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.30 | additive | supplementary | Greedy, stop at first violation | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.30 | additive | supplementary | Sensitivity-guided greedy (ours) | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.30 | additive | supplementary | Greedy + local search | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.30 | additive | supplementary | Context-aware greedy (ours) | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.30 | additive | supplementary | Random search (same evals) | 96.35 | 0.15 | 1.47 | 1.12 | 5.37 | 2.25 | 18.00 | 1.00 | (varies) | 15.22 |
| t4 | 8 | 0.30 | additive | supplementary | Exhaustive (optimum) | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.30 | context | supplementary | All-FP16 | 96.50 | 0.00 | 2.04 | 1.00 | 109.23 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.30 | context | supplementary | All-INT8 | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.30 | context | supplementary | Greedy, stop at first violation | 96.70 | -0.20 | 1.56 | 1.31 | 59.62 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 8 | 0.30 | context | supplementary | Sensitivity-guided greedy (ours) | 96.70 | -0.20 | 1.56 | 1.31 | 59.62 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 8 | 0.30 | context | supplementary | Greedy + local search | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.30 | context | supplementary | Context-aware greedy (ours) | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.30 | context | supplementary | Random search (same evals) | 96.22 | 0.27 | 1.27 | 1.63 | 30.50 | 17.51 | 17.00 | 1.00 | (varies) | 15.21 |
| t4 | 8 | 0.30 | context | supplementary | Exhaustive (optimum) | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.50 | additive | pre-registered | All-FP16 | 96.50 | 0.00 | 1.65 | 1.00 | 18.11 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.50 | additive | pre-registered | All-INT8 | 96.20 | 0.30 | 1.49 | 1.11 | 6.83 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.50 | additive | pre-registered | Greedy, stop at first violation | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.50 | additive | pre-registered | Sensitivity-guided greedy (ours) | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.50 | additive | pre-registered | Greedy + local search | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.50 | additive | pre-registered | Context-aware greedy (ours) | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.50 | additive | pre-registered | Random search (same evals) | 96.28 | 0.22 | 1.46 | 1.13 | 4.65 | 2.03 | 18.00 | 1.00 | (varies) | 14.22 |
| t4 | 8 | 0.50 | additive | pre-registered | Exhaustive (optimum) | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.50 | context | pre-registered | All-FP16 | 96.50 | 0.00 | 2.04 | 1.00 | 109.23 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.50 | context | pre-registered | All-INT8 | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.50 | context | pre-registered | Greedy, stop at first violation | 96.70 | -0.20 | 1.56 | 1.31 | 59.62 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 8 | 0.50 | context | pre-registered | Sensitivity-guided greedy (ours) | 96.70 | -0.20 | 1.56 | 1.31 | 59.62 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 8 | 0.50 | context | pre-registered | Greedy + local search | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.50 | context | pre-registered | Context-aware greedy (ours) | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.50 | context | pre-registered | Random search (same evals) | 96.21 | 0.29 | 1.26 | 1.65 | 29.26 | 17.07 | 17.00 | 1.00 | (varies) | 15.25 |
| t4 | 8 | 0.50 | context | pre-registered | Exhaustive (optimum) | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 1.00 | additive | pre-registered | All-FP16 | 96.50 | 0.00 | 1.65 | 1.00 | 18.11 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 1.00 | additive | pre-registered | All-INT8 | 96.20 | 0.30 | 1.49 | 1.11 | 6.83 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 1.00 | additive | pre-registered | Greedy, stop at first violation | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 1.00 | additive | pre-registered | Sensitivity-guided greedy (ours) | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 1.00 | additive | pre-registered | Greedy + local search | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 1.00 | additive | pre-registered | Context-aware greedy (ours) | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 1.00 | additive | pre-registered | Random search (same evals) | 96.26 | 0.24 | 1.46 | 1.13 | 4.58 | 2.01 | 18.00 | 1.00 | (varies) | 14.15 |
| t4 | 8 | 1.00 | additive | pre-registered | Exhaustive (optimum) | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 1.00 | context | pre-registered | All-FP16 | 96.50 | 0.00 | 2.04 | 1.00 | 109.23 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 1.00 | context | pre-registered | All-INT8 | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 1.00 | context | pre-registered | Greedy, stop at first violation | 96.70 | -0.20 | 1.56 | 1.31 | 59.62 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 8 | 1.00 | context | pre-registered | Sensitivity-guided greedy (ours) | 96.70 | -0.20 | 1.56 | 1.31 | 59.62 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 8 | 1.00 | context | pre-registered | Greedy + local search | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 1.00 | context | pre-registered | Context-aware greedy (ours) | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 1.00 | context | pre-registered | Random search (same evals) | 96.21 | 0.29 | 1.26 | 1.65 | 29.26 | 17.07 | 17.00 | 1.00 | (varies) | 15.25 |
| t4 | 8 | 1.00 | context | pre-registered | Exhaustive (optimum) | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 2.00 | additive | pre-registered | All-FP16 | 96.50 | 0.00 | 1.65 | 1.00 | 18.11 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 2.00 | additive | pre-registered | All-INT8 | 96.20 | 0.30 | 1.49 | 1.11 | 6.83 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 2.00 | additive | pre-registered | Greedy, stop at first violation | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 2.00 | additive | pre-registered | Sensitivity-guided greedy (ours) | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 2.00 | additive | pre-registered | Greedy + local search | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 2.00 | additive | pre-registered | Context-aware greedy (ours) | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 2.00 | additive | pre-registered | Random search (same evals) | 96.26 | 0.24 | 1.46 | 1.13 | 4.58 | 2.01 | 18.00 | 1.00 | (varies) | 14.15 |
| t4 | 8 | 2.00 | additive | pre-registered | Exhaustive (optimum) | 96.30 | 0.20 | 1.40 | 1.18 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 2.00 | context | pre-registered | All-FP16 | 96.50 | 0.00 | 2.04 | 1.00 | 109.23 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 2.00 | context | pre-registered | All-INT8 | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 2.00 | context | pre-registered | Greedy, stop at first violation | 96.70 | -0.20 | 1.56 | 1.31 | 59.62 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 8 | 2.00 | context | pre-registered | Sensitivity-guided greedy (ours) | 96.70 | -0.20 | 1.56 | 1.31 | 59.62 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 8 | 2.00 | context | pre-registered | Greedy + local search | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 2.00 | context | pre-registered | Context-aware greedy (ours) | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 2.00 | context | pre-registered | Random search (same evals) | 96.21 | 0.29 | 1.26 | 1.65 | 29.26 | 17.07 | 17.00 | 1.00 | (varies) | 15.25 |
| t4 | 8 | 2.00 | context | pre-registered | Exhaustive (optimum) | 96.20 | 0.30 | 0.98 | 2.09 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.10 | additive | supplementary | All-FP16 | 96.50 | 0.00 | 7.46 | 1.00 | 36.14 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.10 | additive | supplementary | All-INT8 | 96.20 | 0.30 | 6.05 | 1.23 | 10.45 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.10 | additive | supplementary | Greedy, stop at first violation | 96.50 | 0.00 | 5.92 | 1.26 | 8.04 |  | 17.00 | 1.00 | 0011101110 | 12.18 |
| t4 | 32 | 0.10 | additive | supplementary | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 5.81 | 1.28 | 6.13 |  | 18.00 | 1.00 | 0011111110 | 11.27 |
| t4 | 32 | 0.10 | additive | supplementary | Greedy + local search | 96.40 | 0.10 | 5.63 | 1.32 | 2.89 |  | 23.00 | 1.00 | 0111111100 | 15.91 |
| t4 | 32 | 0.10 | additive | supplementary | Context-aware greedy (ours) | 96.50 | 0.00 | 5.81 | 1.28 | 6.13 |  | 18.00 | 1.00 | 0011111110 | 11.27 |
| t4 | 32 | 0.10 | additive | supplementary | Random search (same evals) | 96.50 | 0.00 | 6.27 | 1.19 | 14.41 | 4.20 | 18.00 | 1.00 | (varies) | 15.65 |
| t4 | 32 | 0.10 | additive | supplementary | Exhaustive (optimum) | 96.40 | 0.10 | 5.48 | 1.36 | 0.00 |  | 1024.00 | 1.00 | 0111101111 | 12.10 |
| t4 | 32 | 0.10 | context | supplementary | All-FP16 | 96.50 | 0.00 | 6.69 | 1.00 | 55.04 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.10 | context | supplementary | All-INT8 | 96.20 | 0.30 | 2.80 | 2.39 | -35.24 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.10 | context | supplementary | Greedy, stop at first violation | 96.70 | -0.20 | 5.05 | 1.32 | 17.05 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 32 | 0.10 | context | supplementary | Sensitivity-guided greedy (ours) | 96.70 | -0.20 | 5.05 | 1.32 | 17.05 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 32 | 0.10 | context | supplementary | Greedy + local search | 96.50 | 0.00 | 4.32 | 1.55 | 0.00 |  | 20.00 | 1.00 | 0011111111 | 11.26 |
| t4 | 32 | 0.10 | context | supplementary | Context-aware greedy (ours) | 96.50 | 0.00 | 4.32 | 1.55 | 0.00 |  | 20.00 | 1.00 | 0011111111 | 11.26 |
| t4 | 32 | 0.10 | context | supplementary | Random search (same evals) | 96.48 | 0.01 | 5.24 | 1.28 | 21.46 | 9.05 | 17.00 | 1.00 | (varies) | 16.51 |
| t4 | 32 | 0.10 | context | supplementary | Exhaustive (optimum) | 96.50 | 0.00 | 4.32 | 1.55 | 0.00 |  | 1024.00 | 1.00 | 0011111111 | 11.26 |
| t4 | 32 | 0.20 | additive | supplementary | All-FP16 | 96.50 | 0.00 | 7.46 | 1.00 | 39.01 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.20 | additive | supplementary | All-INT8 | 96.20 | 0.30 | 6.05 | 1.23 | 12.78 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.20 | additive | supplementary | Greedy, stop at first violation | 96.50 | 0.00 | 5.92 | 1.26 | 10.32 |  | 17.00 | 1.00 | 0011101110 | 12.18 |
| t4 | 32 | 0.20 | additive | supplementary | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 5.81 | 1.28 | 8.37 |  | 18.00 | 1.00 | 0011111110 | 11.27 |
| t4 | 32 | 0.20 | additive | supplementary | Greedy + local search | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 19.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.20 | additive | supplementary | Context-aware greedy (ours) | 96.50 | 0.00 | 5.81 | 1.28 | 8.37 |  | 18.00 | 1.00 | 0011111110 | 11.27 |
| t4 | 32 | 0.20 | additive | supplementary | Random search (same evals) | 96.40 | 0.10 | 6.08 | 1.23 | 13.29 | 5.29 | 18.00 | 1.00 | (varies) | 15.97 |
| t4 | 32 | 0.20 | additive | supplementary | Exhaustive (optimum) | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.20 | context | supplementary | All-FP16 | 96.50 | 0.00 | 6.69 | 1.00 | 80.42 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.20 | context | supplementary | All-INT8 | 96.20 | 0.30 | 2.80 | 2.39 | -24.64 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.20 | context | supplementary | Greedy, stop at first violation | 96.70 | -0.20 | 5.05 | 1.32 | 36.22 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 32 | 0.20 | context | supplementary | Sensitivity-guided greedy (ours) | 96.70 | -0.20 | 5.05 | 1.32 | 36.22 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 32 | 0.20 | context | supplementary | Greedy + local search | 96.30 | 0.20 | 4.05 | 1.65 | 9.25 |  | 28.00 | 1.00 | 0111111111 | 11.19 |
| t4 | 32 | 0.20 | context | supplementary | Context-aware greedy (ours) | 96.30 | 0.20 | 4.05 | 1.65 | 9.25 |  | 20.00 | 1.00 | 0111111111 | 11.19 |
| t4 | 32 | 0.20 | context | supplementary | Random search (same evals) | 96.41 | 0.09 | 5.04 | 1.34 | 35.76 | 11.87 | 17.00 | 1.00 | (varies) | 16.27 |
| t4 | 32 | 0.20 | context | supplementary | Exhaustive (optimum) | 96.30 | 0.20 | 3.71 | 1.80 | 0.00 |  | 1024.00 | 1.00 | 1111101011 | 15.77 |
| t4 | 32 | 0.30 | additive | supplementary | All-FP16 | 96.50 | 0.00 | 7.46 | 1.00 | 39.01 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.30 | additive | supplementary | All-INT8 | 96.20 | 0.30 | 6.05 | 1.23 | 12.78 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.30 | additive | supplementary | Greedy, stop at first violation | 96.50 | 0.00 | 5.92 | 1.26 | 10.32 |  | 17.00 | 1.00 | 0011101110 | 12.18 |
| t4 | 32 | 0.30 | additive | supplementary | Sensitivity-guided greedy (ours) | 96.50 | 0.00 | 5.81 | 1.28 | 8.37 |  | 18.00 | 1.00 | 0011111110 | 11.27 |
| t4 | 32 | 0.30 | additive | supplementary | Greedy + local search | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 19.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.30 | additive | supplementary | Context-aware greedy (ours) | 96.50 | 0.00 | 5.81 | 1.28 | 8.37 |  | 18.00 | 1.00 | 0011111110 | 11.27 |
| t4 | 32 | 0.30 | additive | supplementary | Random search (same evals) | 96.33 | 0.17 | 5.93 | 1.26 | 10.65 | 5.35 | 18.00 | 1.00 | (varies) | 14.38 |
| t4 | 32 | 0.30 | additive | supplementary | Exhaustive (optimum) | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.30 | context | supplementary | All-FP16 | 96.50 | 0.00 | 6.69 | 1.00 | 139.41 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.30 | context | supplementary | All-INT8 | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.30 | context | supplementary | Greedy, stop at first violation | 96.70 | -0.20 | 5.05 | 1.32 | 80.75 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 32 | 0.30 | context | supplementary | Sensitivity-guided greedy (ours) | 96.70 | -0.20 | 5.05 | 1.32 | 80.75 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 32 | 0.30 | context | supplementary | Greedy + local search | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.30 | context | supplementary | Context-aware greedy (ours) | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.30 | context | supplementary | Random search (same evals) | 96.22 | 0.28 | 3.88 | 1.77 | 38.93 | 22.64 | 17.00 | 1.00 | (varies) | 15.71 |
| t4 | 32 | 0.30 | context | supplementary | Exhaustive (optimum) | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.50 | additive | pre-registered | All-FP16 | 96.50 | 0.00 | 7.46 | 1.00 | 39.01 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.50 | additive | pre-registered | All-INT8 | 96.20 | 0.30 | 6.05 | 1.23 | 12.78 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.50 | additive | pre-registered | Greedy, stop at first violation | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.50 | additive | pre-registered | Sensitivity-guided greedy (ours) | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.50 | additive | pre-registered | Greedy + local search | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.50 | additive | pre-registered | Context-aware greedy (ours) | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.50 | additive | pre-registered | Random search (same evals) | 96.28 | 0.22 | 5.86 | 1.27 | 9.30 | 4.95 | 18.00 | 1.00 | (varies) | 13.79 |
| t4 | 32 | 0.50 | additive | pre-registered | Exhaustive (optimum) | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.50 | context | pre-registered | All-FP16 | 96.50 | 0.00 | 6.69 | 1.00 | 139.41 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.50 | context | pre-registered | All-INT8 | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.50 | context | pre-registered | Greedy, stop at first violation | 96.70 | -0.20 | 5.05 | 1.32 | 80.75 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 32 | 0.50 | context | pre-registered | Sensitivity-guided greedy (ours) | 96.70 | -0.20 | 5.05 | 1.32 | 80.75 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 32 | 0.50 | context | pre-registered | Greedy + local search | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.50 | context | pre-registered | Context-aware greedy (ours) | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.50 | context | pre-registered | Random search (same evals) | 96.21 | 0.29 | 3.84 | 1.79 | 37.33 | 21.77 | 17.00 | 1.00 | (varies) | 15.86 |
| t4 | 32 | 0.50 | context | pre-registered | Exhaustive (optimum) | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 1.00 | additive | pre-registered | All-FP16 | 96.50 | 0.00 | 7.46 | 1.00 | 39.01 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 1.00 | additive | pre-registered | All-INT8 | 96.20 | 0.30 | 6.05 | 1.23 | 12.78 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 1.00 | additive | pre-registered | Greedy, stop at first violation | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 1.00 | additive | pre-registered | Sensitivity-guided greedy (ours) | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 1.00 | additive | pre-registered | Greedy + local search | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 1.00 | additive | pre-registered | Context-aware greedy (ours) | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 1.00 | additive | pre-registered | Random search (same evals) | 96.26 | 0.24 | 5.85 | 1.28 | 9.13 | 4.89 | 18.00 | 1.00 | (varies) | 13.97 |
| t4 | 32 | 1.00 | additive | pre-registered | Exhaustive (optimum) | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 1.00 | context | pre-registered | All-FP16 | 96.50 | 0.00 | 6.69 | 1.00 | 139.41 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 1.00 | context | pre-registered | All-INT8 | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 1.00 | context | pre-registered | Greedy, stop at first violation | 96.70 | -0.20 | 5.05 | 1.32 | 80.75 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 32 | 1.00 | context | pre-registered | Sensitivity-guided greedy (ours) | 96.70 | -0.20 | 5.05 | 1.32 | 80.75 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 32 | 1.00 | context | pre-registered | Greedy + local search | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 1.00 | context | pre-registered | Context-aware greedy (ours) | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 1.00 | context | pre-registered | Random search (same evals) | 96.21 | 0.29 | 3.84 | 1.79 | 37.33 | 21.77 | 17.00 | 1.00 | (varies) | 15.86 |
| t4 | 32 | 1.00 | context | pre-registered | Exhaustive (optimum) | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 2.00 | additive | pre-registered | All-FP16 | 96.50 | 0.00 | 7.46 | 1.00 | 39.01 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 2.00 | additive | pre-registered | All-INT8 | 96.20 | 0.30 | 6.05 | 1.23 | 12.78 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 2.00 | additive | pre-registered | Greedy, stop at first violation | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 2.00 | additive | pre-registered | Sensitivity-guided greedy (ours) | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 2.00 | additive | pre-registered | Greedy + local search | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 2.00 | additive | pre-registered | Context-aware greedy (ours) | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 2.00 | additive | pre-registered | Random search (same evals) | 96.26 | 0.24 | 5.85 | 1.28 | 9.13 | 4.89 | 18.00 | 1.00 | (varies) | 13.97 |
| t4 | 32 | 2.00 | additive | pre-registered | Exhaustive (optimum) | 96.30 | 0.20 | 5.36 | 1.39 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 2.00 | context | pre-registered | All-FP16 | 96.50 | 0.00 | 6.69 | 1.00 | 139.41 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 2.00 | context | pre-registered | All-INT8 | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 2.00 | context | pre-registered | Greedy, stop at first violation | 96.70 | -0.20 | 5.05 | 1.32 | 80.75 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 32 | 2.00 | context | pre-registered | Sensitivity-guided greedy (ours) | 96.70 | -0.20 | 5.05 | 1.32 | 80.75 |  | 17.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 32 | 2.00 | context | pre-registered | Greedy + local search | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 2.00 | context | pre-registered | Context-aware greedy (ours) | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 2.00 | context | pre-registered | Random search (same evals) | 96.21 | 0.29 | 3.84 | 1.79 | 37.33 | 21.77 | 17.00 | 1.00 | (varies) | 15.86 |
| t4 | 32 | 2.00 | context | pre-registered | Exhaustive (optimum) | 96.20 | 0.30 | 2.80 | 2.39 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
