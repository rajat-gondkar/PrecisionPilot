| gpu | batch_size | budget_pp | latency_model | budget_kind | method | val_acc | drop_pp | est_latency_ms | speedup | gap_pct | gap_std | n_evals | feasible_rate | config | model_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t4 | 1 | 0.10 | additive | supplementary | All-FP16 | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.10 | additive | supplementary | All-INT8 | 95.68 | 0.18 | 0.65 | 0.82 | 22.47 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.10 | additive | supplementary | PrecisionPilot | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.10 | additive | supplementary | Original greedy (ablation) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.10 | additive | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.10 | additive | supplementary | Random search (same evaluations) | 95.84 | 0.02 | 0.56 | 0.95 | 5.44 | 1.66 | 11.00 | 1.00 | (varies) | 19.16 |
| t4 | 1 | 0.10 | additive | supplementary | Exhaustive (optimum) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 1024.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.10 | context | supplementary | All-FP16 | 95.88 | -0.02 | 0.68 | 1.00 | 20.77 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.10 | context | supplementary | All-INT8 | 95.68 | 0.18 | 0.62 | 1.09 | 10.52 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.10 | context | supplementary | PrecisionPilot | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 20.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 0.10 | context | supplementary | Original greedy (ablation) | 95.88 | -0.02 | 0.68 | 1.00 | 20.77 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.10 | context | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 14.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 0.10 | context | supplementary | Random search (same evaluations) | 95.82 | 0.03 | 0.69 | 0.99 | 22.56 | 4.88 | 20.00 | 1.00 | (varies) | 16.02 |
| t4 | 1 | 0.10 | context | supplementary | Exhaustive (optimum) | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 1024.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 0.20 | additive | supplementary | All-FP16 | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.20 | additive | supplementary | All-INT8 | 95.68 | 0.18 | 0.65 | 0.82 | 22.47 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.20 | additive | supplementary | PrecisionPilot | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.20 | additive | supplementary | Original greedy (ablation) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.20 | additive | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.20 | additive | supplementary | Random search (same evaluations) | 95.84 | 0.02 | 0.56 | 0.95 | 5.39 | 1.59 | 11.00 | 1.00 | (varies) | 19.35 |
| t4 | 1 | 0.20 | additive | supplementary | Exhaustive (optimum) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 1024.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.20 | context | supplementary | All-FP16 | 95.88 | -0.02 | 0.68 | 1.00 | 20.77 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.20 | context | supplementary | All-INT8 | 95.68 | 0.18 | 0.62 | 1.09 | 10.52 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.20 | context | supplementary | PrecisionPilot | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 18.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 0.20 | context | supplementary | Original greedy (ablation) | 95.88 | -0.02 | 0.68 | 1.00 | 20.77 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.20 | context | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 14.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 0.20 | context | supplementary | Random search (same evaluations) | 95.78 | 0.08 | 0.65 | 1.06 | 14.75 | 9.73 | 18.00 | 1.00 | (varies) | 13.34 |
| t4 | 1 | 0.20 | context | supplementary | Exhaustive (optimum) | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 1024.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 0.30 | additive | supplementary | All-FP16 | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.30 | additive | supplementary | All-INT8 | 95.68 | 0.18 | 0.65 | 0.82 | 22.47 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.30 | additive | supplementary | PrecisionPilot | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.30 | additive | supplementary | Original greedy (ablation) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.30 | additive | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.30 | additive | supplementary | Random search (same evaluations) | 95.84 | 0.02 | 0.56 | 0.95 | 5.39 | 1.59 | 11.00 | 1.00 | (varies) | 19.35 |
| t4 | 1 | 0.30 | additive | supplementary | Exhaustive (optimum) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 1024.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.30 | context | supplementary | All-FP16 | 95.88 | -0.02 | 0.68 | 1.00 | 20.77 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.30 | context | supplementary | All-INT8 | 95.68 | 0.18 | 0.62 | 1.09 | 10.52 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.30 | context | supplementary | PrecisionPilot | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 18.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 0.30 | context | supplementary | Original greedy (ablation) | 95.88 | -0.02 | 0.68 | 1.00 | 20.77 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.30 | context | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 14.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 0.30 | context | supplementary | Random search (same evaluations) | 95.78 | 0.08 | 0.65 | 1.06 | 14.75 | 9.73 | 18.00 | 1.00 | (varies) | 13.34 |
| t4 | 1 | 0.30 | context | supplementary | Exhaustive (optimum) | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 1024.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 0.50 | additive | pre-registered | All-FP16 | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.50 | additive | pre-registered | All-INT8 | 95.68 | 0.18 | 0.65 | 0.82 | 22.47 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.50 | additive | pre-registered | PrecisionPilot | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.50 | additive | pre-registered | Original greedy (ablation) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.50 | additive | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.50 | additive | pre-registered | Random search (same evaluations) | 95.84 | 0.02 | 0.56 | 0.95 | 5.39 | 1.59 | 11.00 | 1.00 | (varies) | 19.35 |
| t4 | 1 | 0.50 | additive | pre-registered | Exhaustive (optimum) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 1024.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.50 | context | pre-registered | All-FP16 | 95.88 | -0.02 | 0.68 | 1.00 | 20.77 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.50 | context | pre-registered | All-INT8 | 95.68 | 0.18 | 0.62 | 1.09 | 10.52 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 0.50 | context | pre-registered | PrecisionPilot | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 18.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 0.50 | context | pre-registered | Original greedy (ablation) | 95.88 | -0.02 | 0.68 | 1.00 | 20.77 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 0.50 | context | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 14.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 0.50 | context | pre-registered | Random search (same evaluations) | 95.78 | 0.08 | 0.65 | 1.06 | 14.75 | 9.73 | 18.00 | 1.00 | (varies) | 13.34 |
| t4 | 1 | 0.50 | context | pre-registered | Exhaustive (optimum) | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 1024.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 1.00 | additive | pre-registered | All-FP16 | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 1.00 | additive | pre-registered | All-INT8 | 95.68 | 0.18 | 0.65 | 0.82 | 22.47 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 1.00 | additive | pre-registered | PrecisionPilot | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 1.00 | additive | pre-registered | Original greedy (ablation) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 1.00 | additive | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 1.00 | additive | pre-registered | Random search (same evaluations) | 95.84 | 0.02 | 0.56 | 0.95 | 5.39 | 1.59 | 11.00 | 1.00 | (varies) | 19.35 |
| t4 | 1 | 1.00 | additive | pre-registered | Exhaustive (optimum) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 1024.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 1.00 | context | pre-registered | All-FP16 | 95.88 | -0.02 | 0.68 | 1.00 | 20.77 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 1.00 | context | pre-registered | All-INT8 | 95.68 | 0.18 | 0.62 | 1.09 | 10.52 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 1.00 | context | pre-registered | PrecisionPilot | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 18.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 1.00 | context | pre-registered | Original greedy (ablation) | 95.88 | -0.02 | 0.68 | 1.00 | 20.77 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 1.00 | context | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 14.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 1.00 | context | pre-registered | Random search (same evaluations) | 95.78 | 0.08 | 0.65 | 1.06 | 14.75 | 9.73 | 18.00 | 1.00 | (varies) | 13.34 |
| t4 | 1 | 1.00 | context | pre-registered | Exhaustive (optimum) | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 1024.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 2.00 | additive | pre-registered | All-FP16 | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 2.00 | additive | pre-registered | All-INT8 | 95.68 | 0.18 | 0.65 | 0.82 | 22.47 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 2.00 | additive | pre-registered | PrecisionPilot | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 2.00 | additive | pre-registered | Original greedy (ablation) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 2.00 | additive | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 2.00 | additive | pre-registered | Random search (same evaluations) | 95.84 | 0.02 | 0.56 | 0.95 | 5.39 | 1.59 | 11.00 | 1.00 | (varies) | 19.35 |
| t4 | 1 | 2.00 | additive | pre-registered | Exhaustive (optimum) | 95.88 | -0.02 | 0.53 | 1.00 | 0.00 |  | 1024.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 2.00 | context | pre-registered | All-FP16 | 95.88 | -0.02 | 0.68 | 1.00 | 20.77 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 2.00 | context | pre-registered | All-INT8 | 95.68 | 0.18 | 0.62 | 1.09 | 10.52 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 1 | 2.00 | context | pre-registered | PrecisionPilot | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 18.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 2.00 | context | pre-registered | Original greedy (ablation) | 95.88 | -0.02 | 0.68 | 1.00 | 20.77 |  | 11.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 1 | 2.00 | context | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 14.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 1 | 2.00 | context | pre-registered | Random search (same evaluations) | 95.78 | 0.08 | 0.65 | 1.06 | 14.75 | 9.73 | 18.00 | 1.00 | (varies) | 13.34 |
| t4 | 1 | 2.00 | context | pre-registered | Exhaustive (optimum) | 95.90 | -0.04 | 0.56 | 1.21 | 0.00 |  | 1024.00 | 1.00 | 0001111110 | 11.34 |
| t4 | 8 | 0.10 | additive | supplementary | All-FP16 | 95.88 | -0.02 | 1.64 | 1.00 | 17.92 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.10 | additive | supplementary | All-INT8 | 95.68 | 0.18 | 1.49 | 1.10 | 7.02 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.10 | additive | supplementary | PrecisionPilot | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 25.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.10 | additive | supplementary | Original greedy (ablation) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.10 | additive | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.10 | additive | supplementary | Random search (same evaluations) | 95.83 | 0.03 | 1.46 | 1.12 | 4.98 | 1.64 | 25.00 | 1.00 | (varies) | 14.62 |
| t4 | 8 | 0.10 | additive | supplementary | Exhaustive (optimum) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.10 | context | supplementary | All-FP16 | 95.88 | -0.02 | 2.09 | 1.00 | 87.77 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.10 | context | supplementary | All-INT8 | 95.68 | 0.18 | 0.99 | 2.11 | -10.98 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.10 | context | supplementary | PrecisionPilot | 95.78 | 0.08 | 1.11 | 1.88 | 0.00 |  | 50.00 | 1.00 | 1111111101 | 15.90 |
| t4 | 8 | 0.10 | context | supplementary | Original greedy (ablation) | 95.82 | 0.04 | 1.57 | 1.33 | 41.31 |  | 18.00 | 1.00 | 0010111111 | 11.49 |
| t4 | 8 | 0.10 | context | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.78 | 0.08 | 1.31 | 1.59 | 17.73 |  | 20.00 | 1.00 | 0111111111 | 11.19 |
| t4 | 8 | 0.10 | context | supplementary | Random search (same evaluations) | 95.80 | 0.06 | 1.40 | 1.50 | 26.45 | 11.49 | 50.00 | 1.00 | (varies) | 14.99 |
| t4 | 8 | 0.10 | context | supplementary | Exhaustive (optimum) | 95.78 | 0.08 | 1.11 | 1.88 | 0.00 |  | 1024.00 | 1.00 | 1111111101 | 15.90 |
| t4 | 8 | 0.20 | additive | supplementary | All-FP16 | 95.88 | -0.02 | 1.64 | 1.00 | 17.92 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.20 | additive | supplementary | All-INT8 | 95.68 | 0.18 | 1.49 | 1.10 | 7.02 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.20 | additive | supplementary | PrecisionPilot | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 22.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.20 | additive | supplementary | Original greedy (ablation) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.20 | additive | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.20 | additive | supplementary | Random search (same evaluations) | 95.76 | 0.10 | 1.45 | 1.13 | 4.00 | 1.87 | 22.00 | 1.00 | (varies) | 12.96 |
| t4 | 8 | 0.20 | additive | supplementary | Exhaustive (optimum) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.20 | context | supplementary | All-FP16 | 95.88 | -0.02 | 2.09 | 1.00 | 110.93 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.20 | context | supplementary | All-INT8 | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.20 | context | supplementary | PrecisionPilot | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 25.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.20 | context | supplementary | Original greedy (ablation) | 95.72 | 0.14 | 1.47 | 1.42 | 48.53 |  | 18.00 | 1.00 | 0110111111 | 11.42 |
| t4 | 8 | 0.20 | context | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.20 | context | supplementary | Random search (same evaluations) | 95.69 | 0.17 | 1.28 | 1.64 | 29.85 | 11.92 | 25.00 | 1.00 | (varies) | 14.92 |
| t4 | 8 | 0.20 | context | supplementary | Exhaustive (optimum) | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.30 | additive | supplementary | All-FP16 | 95.88 | -0.02 | 1.64 | 1.00 | 17.92 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.30 | additive | supplementary | All-INT8 | 95.68 | 0.18 | 1.49 | 1.10 | 7.02 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.30 | additive | supplementary | PrecisionPilot | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 22.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.30 | additive | supplementary | Original greedy (ablation) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.30 | additive | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.30 | additive | supplementary | Random search (same evaluations) | 95.76 | 0.10 | 1.45 | 1.13 | 4.00 | 1.87 | 22.00 | 1.00 | (varies) | 12.96 |
| t4 | 8 | 0.30 | additive | supplementary | Exhaustive (optimum) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.30 | context | supplementary | All-FP16 | 95.88 | -0.02 | 2.09 | 1.00 | 110.93 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.30 | context | supplementary | All-INT8 | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.30 | context | supplementary | PrecisionPilot | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 23.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.30 | context | supplementary | Original greedy (ablation) | 95.72 | 0.14 | 1.47 | 1.42 | 48.53 |  | 18.00 | 1.00 | 0110111111 | 11.42 |
| t4 | 8 | 0.30 | context | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.30 | context | supplementary | Random search (same evaluations) | 95.68 | 0.18 | 1.25 | 1.68 | 26.49 | 10.45 | 23.00 | 1.00 | (varies) | 14.66 |
| t4 | 8 | 0.30 | context | supplementary | Exhaustive (optimum) | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.50 | additive | pre-registered | All-FP16 | 95.88 | -0.02 | 1.64 | 1.00 | 17.92 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.50 | additive | pre-registered | All-INT8 | 95.68 | 0.18 | 1.49 | 1.10 | 7.02 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.50 | additive | pre-registered | PrecisionPilot | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 22.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.50 | additive | pre-registered | Original greedy (ablation) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.50 | additive | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.50 | additive | pre-registered | Random search (same evaluations) | 95.76 | 0.10 | 1.45 | 1.13 | 4.00 | 1.87 | 22.00 | 1.00 | (varies) | 12.96 |
| t4 | 8 | 0.50 | additive | pre-registered | Exhaustive (optimum) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 0.50 | context | pre-registered | All-FP16 | 95.88 | -0.02 | 2.09 | 1.00 | 110.93 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 0.50 | context | pre-registered | All-INT8 | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.50 | context | pre-registered | PrecisionPilot | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 23.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.50 | context | pre-registered | Original greedy (ablation) | 95.72 | 0.14 | 1.47 | 1.42 | 48.53 |  | 18.00 | 1.00 | 0110111111 | 11.42 |
| t4 | 8 | 0.50 | context | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 0.50 | context | pre-registered | Random search (same evaluations) | 95.68 | 0.18 | 1.25 | 1.68 | 26.49 | 10.45 | 23.00 | 1.00 | (varies) | 14.66 |
| t4 | 8 | 0.50 | context | pre-registered | Exhaustive (optimum) | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 1.00 | additive | pre-registered | All-FP16 | 95.88 | -0.02 | 1.64 | 1.00 | 17.92 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 1.00 | additive | pre-registered | All-INT8 | 95.68 | 0.18 | 1.49 | 1.10 | 7.02 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 1.00 | additive | pre-registered | PrecisionPilot | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 22.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 1.00 | additive | pre-registered | Original greedy (ablation) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 1.00 | additive | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 1.00 | additive | pre-registered | Random search (same evaluations) | 95.76 | 0.10 | 1.45 | 1.13 | 4.00 | 1.87 | 22.00 | 1.00 | (varies) | 12.96 |
| t4 | 8 | 1.00 | additive | pre-registered | Exhaustive (optimum) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 1.00 | context | pre-registered | All-FP16 | 95.88 | -0.02 | 2.09 | 1.00 | 110.93 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 1.00 | context | pre-registered | All-INT8 | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 1.00 | context | pre-registered | PrecisionPilot | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 23.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 1.00 | context | pre-registered | Original greedy (ablation) | 95.72 | 0.14 | 1.47 | 1.42 | 48.53 |  | 18.00 | 1.00 | 0110111111 | 11.42 |
| t4 | 8 | 1.00 | context | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 1.00 | context | pre-registered | Random search (same evaluations) | 95.68 | 0.18 | 1.25 | 1.68 | 26.49 | 10.45 | 23.00 | 1.00 | (varies) | 14.66 |
| t4 | 8 | 1.00 | context | pre-registered | Exhaustive (optimum) | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 2.00 | additive | pre-registered | All-FP16 | 95.88 | -0.02 | 1.64 | 1.00 | 17.92 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 2.00 | additive | pre-registered | All-INT8 | 95.68 | 0.18 | 1.49 | 1.10 | 7.02 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 2.00 | additive | pre-registered | PrecisionPilot | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 22.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 2.00 | additive | pre-registered | Original greedy (ablation) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 2.00 | additive | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 2.00 | additive | pre-registered | Random search (same evaluations) | 95.76 | 0.10 | 1.45 | 1.13 | 4.00 | 1.87 | 22.00 | 1.00 | (varies) | 12.96 |
| t4 | 8 | 2.00 | additive | pre-registered | Exhaustive (optimum) | 95.76 | 0.10 | 1.39 | 1.18 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 8 | 2.00 | context | pre-registered | All-FP16 | 95.88 | -0.02 | 2.09 | 1.00 | 110.93 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 8 | 2.00 | context | pre-registered | All-INT8 | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 2.00 | context | pre-registered | PrecisionPilot | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 23.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 2.00 | context | pre-registered | Original greedy (ablation) | 95.72 | 0.14 | 1.47 | 1.42 | 48.53 |  | 18.00 | 1.00 | 0110111111 | 11.42 |
| t4 | 8 | 2.00 | context | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 8 | 2.00 | context | pre-registered | Random search (same evaluations) | 95.68 | 0.18 | 1.25 | 1.68 | 26.49 | 10.45 | 23.00 | 1.00 | (varies) | 14.66 |
| t4 | 8 | 2.00 | context | pre-registered | Exhaustive (optimum) | 95.68 | 0.18 | 0.99 | 2.11 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.10 | additive | supplementary | All-FP16 | 95.88 | -0.02 | 7.58 | 1.00 | 31.40 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.10 | additive | supplementary | All-INT8 | 95.68 | 0.18 | 6.46 | 1.17 | 12.05 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.10 | additive | supplementary | PrecisionPilot | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 25.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.10 | additive | supplementary | Original greedy (ablation) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.10 | additive | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.10 | additive | supplementary | Random search (same evaluations) | 95.82 | 0.04 | 6.27 | 1.21 | 8.77 | 2.87 | 25.00 | 1.00 | (varies) | 14.29 |
| t4 | 32 | 0.10 | additive | supplementary | Exhaustive (optimum) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.10 | context | supplementary | All-FP16 | 95.88 | -0.02 | 6.92 | 1.00 | 120.26 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.10 | context | supplementary | All-INT8 | 95.68 | 0.18 | 2.88 | 2.40 | -8.24 |  | 1.00 | 0.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.10 | context | supplementary | PrecisionPilot | 95.78 | 0.08 | 3.14 | 2.20 | 0.00 |  | 50.00 | 1.00 | 1111111101 | 15.90 |
| t4 | 32 | 0.10 | context | supplementary | Original greedy (ablation) | 95.76 | 0.10 | 5.22 | 1.33 | 66.15 |  | 16.00 | 1.00 | 0000111111 | 11.56 |
| t4 | 32 | 0.10 | context | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.78 | 0.08 | 4.22 | 1.64 | 34.30 |  | 20.00 | 1.00 | 0111111111 | 11.19 |
| t4 | 32 | 0.10 | context | supplementary | Random search (same evaluations) | 95.80 | 0.06 | 4.41 | 1.59 | 40.50 | 16.22 | 50.00 | 1.00 | (varies) | 14.99 |
| t4 | 32 | 0.10 | context | supplementary | Exhaustive (optimum) | 95.78 | 0.08 | 3.14 | 2.20 | 0.00 |  | 1024.00 | 1.00 | 1111111101 | 15.90 |
| t4 | 32 | 0.20 | additive | supplementary | All-FP16 | 95.88 | -0.02 | 7.58 | 1.00 | 31.40 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.20 | additive | supplementary | All-INT8 | 95.68 | 0.18 | 6.46 | 1.17 | 12.05 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.20 | additive | supplementary | PrecisionPilot | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 22.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.20 | additive | supplementary | Original greedy (ablation) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.20 | additive | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.20 | additive | supplementary | Random search (same evaluations) | 95.76 | 0.10 | 6.17 | 1.23 | 6.90 | 3.42 | 22.00 | 1.00 | (varies) | 13.01 |
| t4 | 32 | 0.20 | additive | supplementary | Exhaustive (optimum) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.20 | context | supplementary | All-FP16 | 95.88 | -0.02 | 6.92 | 1.00 | 140.04 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.20 | context | supplementary | All-INT8 | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.20 | context | supplementary | PrecisionPilot | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 23.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.20 | context | supplementary | Original greedy (ablation) | 95.76 | 0.10 | 5.22 | 1.33 | 81.07 |  | 16.00 | 1.00 | 0000111111 | 11.56 |
| t4 | 32 | 0.20 | context | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.20 | context | supplementary | Random search (same evaluations) | 95.69 | 0.17 | 3.95 | 1.79 | 37.07 | 20.30 | 23.00 | 1.00 | (varies) | 16.55 |
| t4 | 32 | 0.20 | context | supplementary | Exhaustive (optimum) | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.30 | additive | supplementary | All-FP16 | 95.88 | -0.02 | 7.58 | 1.00 | 31.40 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.30 | additive | supplementary | All-INT8 | 95.68 | 0.18 | 6.46 | 1.17 | 12.05 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.30 | additive | supplementary | PrecisionPilot | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 22.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.30 | additive | supplementary | Original greedy (ablation) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.30 | additive | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.30 | additive | supplementary | Random search (same evaluations) | 95.76 | 0.10 | 6.17 | 1.23 | 6.90 | 3.42 | 22.00 | 1.00 | (varies) | 13.01 |
| t4 | 32 | 0.30 | additive | supplementary | Exhaustive (optimum) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.30 | context | supplementary | All-FP16 | 95.88 | -0.02 | 6.92 | 1.00 | 140.04 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.30 | context | supplementary | All-INT8 | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.30 | context | supplementary | PrecisionPilot | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 23.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.30 | context | supplementary | Original greedy (ablation) | 95.76 | 0.10 | 5.22 | 1.33 | 81.07 |  | 16.00 | 1.00 | 0000111111 | 11.56 |
| t4 | 32 | 0.30 | context | supplementary | Dynamic greedy, top-1 ranked (ablation) | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.30 | context | supplementary | Random search (same evaluations) | 95.68 | 0.18 | 3.89 | 1.81 | 34.84 | 17.29 | 23.00 | 1.00 | (varies) | 15.61 |
| t4 | 32 | 0.30 | context | supplementary | Exhaustive (optimum) | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.50 | additive | pre-registered | All-FP16 | 95.88 | -0.02 | 7.58 | 1.00 | 31.40 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.50 | additive | pre-registered | All-INT8 | 95.68 | 0.18 | 6.46 | 1.17 | 12.05 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.50 | additive | pre-registered | PrecisionPilot | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 22.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.50 | additive | pre-registered | Original greedy (ablation) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.50 | additive | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.50 | additive | pre-registered | Random search (same evaluations) | 95.76 | 0.10 | 6.17 | 1.23 | 6.90 | 3.42 | 22.00 | 1.00 | (varies) | 13.01 |
| t4 | 32 | 0.50 | additive | pre-registered | Exhaustive (optimum) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 0.50 | context | pre-registered | All-FP16 | 95.88 | -0.02 | 6.92 | 1.00 | 140.04 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 0.50 | context | pre-registered | All-INT8 | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.50 | context | pre-registered | PrecisionPilot | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 23.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.50 | context | pre-registered | Original greedy (ablation) | 95.76 | 0.10 | 5.22 | 1.33 | 81.07 |  | 16.00 | 1.00 | 0000111111 | 11.56 |
| t4 | 32 | 0.50 | context | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 0.50 | context | pre-registered | Random search (same evaluations) | 95.68 | 0.18 | 3.89 | 1.81 | 34.84 | 17.29 | 23.00 | 1.00 | (varies) | 15.61 |
| t4 | 32 | 0.50 | context | pre-registered | Exhaustive (optimum) | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 1.00 | additive | pre-registered | All-FP16 | 95.88 | -0.02 | 7.58 | 1.00 | 31.40 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 1.00 | additive | pre-registered | All-INT8 | 95.68 | 0.18 | 6.46 | 1.17 | 12.05 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 1.00 | additive | pre-registered | PrecisionPilot | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 22.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 1.00 | additive | pre-registered | Original greedy (ablation) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 1.00 | additive | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 1.00 | additive | pre-registered | Random search (same evaluations) | 95.76 | 0.10 | 6.17 | 1.23 | 6.90 | 3.42 | 22.00 | 1.00 | (varies) | 13.01 |
| t4 | 32 | 1.00 | additive | pre-registered | Exhaustive (optimum) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 1.00 | context | pre-registered | All-FP16 | 95.88 | -0.02 | 6.92 | 1.00 | 140.04 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 1.00 | context | pre-registered | All-INT8 | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 1.00 | context | pre-registered | PrecisionPilot | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 23.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 1.00 | context | pre-registered | Original greedy (ablation) | 95.76 | 0.10 | 5.22 | 1.33 | 81.07 |  | 16.00 | 1.00 | 0000111111 | 11.56 |
| t4 | 32 | 1.00 | context | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 1.00 | context | pre-registered | Random search (same evaluations) | 95.68 | 0.18 | 3.89 | 1.81 | 34.84 | 17.29 | 23.00 | 1.00 | (varies) | 15.61 |
| t4 | 32 | 1.00 | context | pre-registered | Exhaustive (optimum) | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 2.00 | additive | pre-registered | All-FP16 | 95.88 | -0.02 | 7.58 | 1.00 | 31.40 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 2.00 | additive | pre-registered | All-INT8 | 95.68 | 0.18 | 6.46 | 1.17 | 12.05 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 2.00 | additive | pre-registered | PrecisionPilot | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 22.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 2.00 | additive | pre-registered | Original greedy (ablation) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 2.00 | additive | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 18.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 2.00 | additive | pre-registered | Random search (same evaluations) | 95.76 | 0.10 | 6.17 | 1.23 | 6.90 | 3.42 | 22.00 | 1.00 | (varies) | 13.01 |
| t4 | 32 | 2.00 | additive | pre-registered | Exhaustive (optimum) | 95.76 | 0.10 | 5.77 | 1.31 | 0.00 |  | 1024.00 | 1.00 | 0111111110 | 11.19 |
| t4 | 32 | 2.00 | context | pre-registered | All-FP16 | 95.88 | -0.02 | 6.92 | 1.00 | 140.04 |  | 1.00 | 1.00 | 0000000000 | 22.35 |
| t4 | 32 | 2.00 | context | pre-registered | All-INT8 | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 1.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 2.00 | context | pre-registered | PrecisionPilot | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 23.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 2.00 | context | pre-registered | Original greedy (ablation) | 95.76 | 0.10 | 5.22 | 1.33 | 81.07 |  | 16.00 | 1.00 | 0000111111 | 11.56 |
| t4 | 32 | 2.00 | context | pre-registered | Dynamic greedy, top-1 ranked (ablation) | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 20.00 | 1.00 | 1111111111 | 11.18 |
| t4 | 32 | 2.00 | context | pre-registered | Random search (same evaluations) | 95.68 | 0.18 | 3.89 | 1.81 | 34.84 | 17.29 | 23.00 | 1.00 | (varies) | 15.61 |
| t4 | 32 | 2.00 | context | pre-registered | Exhaustive (optimum) | 95.68 | 0.18 | 2.88 | 2.40 | 0.00 |  | 1024.00 | 1.00 | 1111111111 | 11.18 |
