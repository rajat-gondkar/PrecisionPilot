| gpu | batch_size | budget_pp | latency_model | method | config | n_int8 | drop_pp | feasible | n_evals | est_latency_ms | measured_ms | real_speedup_vs_fp16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t4 | 1 | 0.10 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.10 | additive | All-INT8 | 1111111111 | 10 | 0.30 | False | 1 | 0.68 | 0.84 | 1.23 |
| t4 | 1 | 0.10 | additive | Sensitivity-guided greedy (ours) | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.10 | additive | Greedy + local search | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.10 | additive | Context-aware greedy (ours) | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.10 | additive | Exhaustive (optimum) | 0000000000 | 0 | 0.00 | True | 1024 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.20 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.20 | additive | All-INT8 | 1111111111 | 10 | 0.30 | False | 1 | 0.68 | 0.84 | 1.23 |
| t4 | 1 | 0.20 | additive | Sensitivity-guided greedy (ours) | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.20 | additive | Greedy + local search | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.20 | additive | Context-aware greedy (ours) | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.20 | additive | Exhaustive (optimum) | 0000000000 | 0 | 0.00 | True | 1024 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.30 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.30 | additive | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 0.68 | 0.84 | 1.23 |
| t4 | 1 | 0.30 | additive | Sensitivity-guided greedy (ours) | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.30 | additive | Greedy + local search | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.30 | additive | Context-aware greedy (ours) | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.30 | additive | Exhaustive (optimum) | 0000000000 | 0 | 0.00 | True | 1024 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.50 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.50 | additive | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 0.68 | 0.84 | 1.23 |
| t4 | 1 | 0.50 | additive | Sensitivity-guided greedy (ours) | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.50 | additive | Greedy + local search | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.50 | additive | Context-aware greedy (ours) | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 0.50 | additive | Exhaustive (optimum) | 0000000000 | 0 | 0.00 | True | 1024 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 1.00 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 1.00 | additive | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 0.68 | 0.84 | 1.23 |
| t4 | 1 | 1.00 | additive | Sensitivity-guided greedy (ours) | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 1.00 | additive | Greedy + local search | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 1.00 | additive | Context-aware greedy (ours) | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 1.00 | additive | Exhaustive (optimum) | 0000000000 | 0 | 0.00 | True | 1024 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 2.00 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 2.00 | additive | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 0.68 | 0.84 | 1.23 |
| t4 | 1 | 2.00 | additive | Sensitivity-guided greedy (ours) | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 2.00 | additive | Greedy + local search | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 2.00 | additive | Context-aware greedy (ours) | 0000000000 | 0 | 0.00 | True | 11 | 0.54 | 1.04 | 1.00 |
| t4 | 1 | 2.00 | additive | Exhaustive (optimum) | 0000000000 | 0 | 0.00 | True | 1024 | 0.54 | 1.04 | 1.00 |
| t4 | 8 | 0.10 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 1.65 | 2.35 | 1.00 |
| t4 | 8 | 0.10 | additive | All-INT8 | 1111111111 | 10 | 0.30 | False | 1 | 1.49 | 1.76 | 1.33 |
| t4 | 8 | 0.10 | additive | Sensitivity-guided greedy (ours) | 0011111110 | 7 | 0.00 | True | 18 | 1.43 | 1.44 | 1.63 |
| t4 | 8 | 0.10 | additive | Greedy + local search | 0111111100 | 7 | 0.10 | True | 21 | 1.43 | 1.47 | 1.60 |
| t4 | 8 | 0.10 | additive | Context-aware greedy (ours) | 0011111110 | 7 | 0.00 | True | 18 | 1.43 | 1.44 | 1.63 |
| t4 | 8 | 0.10 | additive | Exhaustive (optimum) | 0111111100 | 7 | 0.10 | True | 1024 | 1.43 | 1.47 | 1.60 |
| t4 | 8 | 0.20 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 1.65 | 2.35 | 1.00 |
| t4 | 8 | 0.20 | additive | All-INT8 | 1111111111 | 10 | 0.30 | False | 1 | 1.49 | 1.76 | 1.33 |
| t4 | 8 | 0.20 | additive | Sensitivity-guided greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 0.20 | additive | Greedy + local search | 0111111110 | 8 | 0.20 | True | 18 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 0.20 | additive | Context-aware greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 0.20 | additive | Exhaustive (optimum) | 0111111110 | 8 | 0.20 | True | 1024 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 0.30 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 1.65 | 2.35 | 1.00 |
| t4 | 8 | 0.30 | additive | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 1.49 | 1.76 | 1.33 |
| t4 | 8 | 0.30 | additive | Sensitivity-guided greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 0.30 | additive | Greedy + local search | 0111111110 | 8 | 0.20 | True | 18 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 0.30 | additive | Context-aware greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 0.30 | additive | Exhaustive (optimum) | 0111111110 | 8 | 0.20 | True | 1024 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 0.50 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 1.65 | 2.35 | 1.00 |
| t4 | 8 | 0.50 | additive | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 1.49 | 1.76 | 1.33 |
| t4 | 8 | 0.50 | additive | Sensitivity-guided greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 0.50 | additive | Greedy + local search | 0111111110 | 8 | 0.20 | True | 18 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 0.50 | additive | Context-aware greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 0.50 | additive | Exhaustive (optimum) | 0111111110 | 8 | 0.20 | True | 1024 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 1.00 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 1.65 | 2.35 | 1.00 |
| t4 | 8 | 1.00 | additive | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 1.49 | 1.76 | 1.33 |
| t4 | 8 | 1.00 | additive | Sensitivity-guided greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 1.00 | additive | Greedy + local search | 0111111110 | 8 | 0.20 | True | 18 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 1.00 | additive | Context-aware greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 1.00 | additive | Exhaustive (optimum) | 0111111110 | 8 | 0.20 | True | 1024 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 2.00 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 1.65 | 2.35 | 1.00 |
| t4 | 8 | 2.00 | additive | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 1.49 | 1.76 | 1.33 |
| t4 | 8 | 2.00 | additive | Sensitivity-guided greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 2.00 | additive | Greedy + local search | 0111111110 | 8 | 0.20 | True | 18 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 2.00 | additive | Context-aware greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 1.40 | 1.29 | 1.83 |
| t4 | 8 | 2.00 | additive | Exhaustive (optimum) | 0111111110 | 8 | 0.20 | True | 1024 | 1.40 | 1.29 | 1.83 |
| t4 | 32 | 0.10 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 7.46 | 6.66 | 1.00 |
| t4 | 32 | 0.10 | additive | All-INT8 | 1111111111 | 10 | 0.30 | False | 1 | 6.05 | 2.91 | 2.29 |
| t4 | 32 | 0.10 | additive | Sensitivity-guided greedy (ours) | 0011111110 | 7 | 0.00 | True | 18 | 5.81 | 4.53 | 1.47 |
| t4 | 32 | 0.10 | additive | Greedy + local search | 0111111100 | 7 | 0.10 | True | 23 | 5.63 | 4.60 | 1.45 |
| t4 | 32 | 0.10 | additive | Context-aware greedy (ours) | 0011111110 | 7 | 0.00 | True | 18 | 5.81 | 4.53 | 1.47 |
| t4 | 32 | 0.10 | additive | Exhaustive (optimum) | 0111101111 | 8 | 0.10 | True | 1024 | 5.48 | 4.60 | 1.45 |
| t4 | 32 | 0.20 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 7.46 | 6.66 | 1.00 |
| t4 | 32 | 0.20 | additive | All-INT8 | 1111111111 | 10 | 0.30 | False | 1 | 6.05 | 2.91 | 2.29 |
| t4 | 32 | 0.20 | additive | Sensitivity-guided greedy (ours) | 0011111110 | 7 | 0.00 | True | 18 | 5.81 | 4.53 | 1.47 |
| t4 | 32 | 0.20 | additive | Greedy + local search | 0111111110 | 8 | 0.20 | True | 19 | 5.36 | 4.09 | 1.63 |
| t4 | 32 | 0.20 | additive | Context-aware greedy (ours) | 0011111110 | 7 | 0.00 | True | 18 | 5.81 | 4.53 | 1.47 |
| t4 | 32 | 0.20 | additive | Exhaustive (optimum) | 0111111110 | 8 | 0.20 | True | 1024 | 5.36 | 4.09 | 1.63 |
| t4 | 32 | 0.30 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 7.46 | 6.66 | 1.00 |
| t4 | 32 | 0.30 | additive | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 6.05 | 2.91 | 2.29 |
| t4 | 32 | 0.30 | additive | Sensitivity-guided greedy (ours) | 0011111110 | 7 | 0.00 | True | 18 | 5.81 | 4.53 | 1.47 |
| t4 | 32 | 0.30 | additive | Greedy + local search | 0111111110 | 8 | 0.20 | True | 19 | 5.36 | 4.09 | 1.63 |
| t4 | 32 | 0.30 | additive | Context-aware greedy (ours) | 0011111110 | 7 | 0.00 | True | 18 | 5.81 | 4.53 | 1.47 |
| t4 | 32 | 0.30 | additive | Exhaustive (optimum) | 0111111110 | 8 | 0.20 | True | 1024 | 5.36 | 4.09 | 1.63 |
| t4 | 32 | 0.50 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 7.46 | 6.66 | 1.00 |
| t4 | 32 | 0.50 | additive | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 6.05 | 2.91 | 2.29 |
| t4 | 32 | 0.50 | additive | Sensitivity-guided greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 5.36 | 4.09 | 1.63 |
| t4 | 32 | 0.50 | additive | Greedy + local search | 0111111110 | 8 | 0.20 | True | 18 | 5.36 | 4.09 | 1.63 |
| t4 | 32 | 0.50 | additive | Context-aware greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 5.36 | 4.09 | 1.63 |
| t4 | 32 | 0.50 | additive | Exhaustive (optimum) | 0111111110 | 8 | 0.20 | True | 1024 | 5.36 | 4.09 | 1.63 |
| t4 | 32 | 1.00 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 7.46 | 6.66 | 1.00 |
| t4 | 32 | 1.00 | additive | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 6.05 | 2.91 | 2.29 |
| t4 | 32 | 1.00 | additive | Sensitivity-guided greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 5.36 | 4.09 | 1.63 |
| t4 | 32 | 1.00 | additive | Greedy + local search | 0111111110 | 8 | 0.20 | True | 18 | 5.36 | 4.09 | 1.63 |
| t4 | 32 | 1.00 | additive | Context-aware greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 5.36 | 4.09 | 1.63 |
| t4 | 32 | 1.00 | additive | Exhaustive (optimum) | 0111111110 | 8 | 0.20 | True | 1024 | 5.36 | 4.09 | 1.63 |
| t4 | 32 | 2.00 | additive | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 7.46 | 6.66 | 1.00 |
| t4 | 32 | 2.00 | additive | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 6.05 | 2.91 | 2.29 |
| t4 | 32 | 2.00 | additive | Sensitivity-guided greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 5.36 | 4.09 | 1.63 |
| t4 | 32 | 2.00 | additive | Greedy + local search | 0111111110 | 8 | 0.20 | True | 18 | 5.36 | 4.09 | 1.63 |
| t4 | 32 | 2.00 | additive | Context-aware greedy (ours) | 0111111110 | 8 | 0.20 | True | 18 | 5.36 | 4.09 | 1.63 |
| t4 | 32 | 2.00 | additive | Exhaustive (optimum) | 0111111110 | 8 | 0.20 | True | 1024 | 5.36 | 4.09 | 1.63 |
| t4 | 1 | 0.10 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 0.70 | 1.04 | 1.00 |
| t4 | 1 | 0.10 | context | All-INT8 | 1111111111 | 10 | 0.30 | False | 1 | 0.60 | 0.84 | 1.23 |
| t4 | 1 | 0.10 | context | Sensitivity-guided greedy (ours) | 1010000000 | 2 | 0.00 | True | 12 | 0.65 | 0.77 | 1.35 |
| t4 | 1 | 0.10 | context | Greedy + local search | 1011100000 | 4 | 0.10 | True | 14 | 0.58 | 0.71 | 1.46 |
| t4 | 1 | 0.10 | context | Context-aware greedy (ours) | 1011100110 | 6 | 0.10 | True | 16 | 0.53 | 0.76 | 1.37 |
| t4 | 1 | 0.10 | context | Exhaustive (optimum) | 1011100110 | 6 | 0.10 | True | 1024 | 0.53 | 0.76 | 1.37 |
| t4 | 1 | 0.20 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 0.70 | 1.04 | 1.00 |
| t4 | 1 | 0.20 | context | All-INT8 | 1111111111 | 10 | 0.30 | False | 1 | 0.60 | 0.84 | 1.23 |
| t4 | 1 | 0.20 | context | Sensitivity-guided greedy (ours) | 1010000000 | 2 | 0.00 | True | 12 | 0.65 | 0.77 | 1.35 |
| t4 | 1 | 0.20 | context | Greedy + local search | 1011100000 | 4 | 0.10 | True | 14 | 0.58 | 0.71 | 1.46 |
| t4 | 1 | 0.20 | context | Context-aware greedy (ours) | 1011111110 | 8 | 0.20 | True | 16 | 0.52 | 0.59 | 1.75 |
| t4 | 1 | 0.20 | context | Exhaustive (optimum) | 1011111110 | 8 | 0.20 | True | 1024 | 0.52 | 0.59 | 1.75 |
| t4 | 1 | 0.30 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 0.70 | 1.04 | 1.00 |
| t4 | 1 | 0.30 | context | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 0.60 | 0.84 | 1.23 |
| t4 | 1 | 0.30 | context | Sensitivity-guided greedy (ours) | 1010000000 | 2 | 0.00 | True | 12 | 0.65 | 0.77 | 1.35 |
| t4 | 1 | 0.30 | context | Greedy + local search | 1011100000 | 4 | 0.10 | True | 14 | 0.58 | 0.71 | 1.46 |
| t4 | 1 | 0.30 | context | Context-aware greedy (ours) | 1011111110 | 8 | 0.20 | True | 16 | 0.52 | 0.59 | 1.75 |
| t4 | 1 | 0.30 | context | Exhaustive (optimum) | 1011111110 | 8 | 0.20 | True | 1024 | 0.52 | 0.59 | 1.75 |
| t4 | 1 | 0.50 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 0.70 | 1.04 | 1.00 |
| t4 | 1 | 0.50 | context | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 0.60 | 0.84 | 1.23 |
| t4 | 1 | 0.50 | context | Sensitivity-guided greedy (ours) | 1010000000 | 2 | 0.00 | True | 12 | 0.65 | 0.77 | 1.35 |
| t4 | 1 | 0.50 | context | Greedy + local search | 1011100000 | 4 | 0.10 | True | 14 | 0.58 | 0.71 | 1.46 |
| t4 | 1 | 0.50 | context | Context-aware greedy (ours) | 1011111110 | 8 | 0.20 | True | 16 | 0.52 | 0.59 | 1.75 |
| t4 | 1 | 0.50 | context | Exhaustive (optimum) | 1011111110 | 8 | 0.20 | True | 1024 | 0.52 | 0.59 | 1.75 |
| t4 | 1 | 1.00 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 0.70 | 1.04 | 1.00 |
| t4 | 1 | 1.00 | context | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 0.60 | 0.84 | 1.23 |
| t4 | 1 | 1.00 | context | Sensitivity-guided greedy (ours) | 1010000000 | 2 | 0.00 | True | 12 | 0.65 | 0.77 | 1.35 |
| t4 | 1 | 1.00 | context | Greedy + local search | 1011100000 | 4 | 0.10 | True | 14 | 0.58 | 0.71 | 1.46 |
| t4 | 1 | 1.00 | context | Context-aware greedy (ours) | 1011111110 | 8 | 0.20 | True | 16 | 0.52 | 0.59 | 1.75 |
| t4 | 1 | 1.00 | context | Exhaustive (optimum) | 1011111110 | 8 | 0.20 | True | 1024 | 0.52 | 0.59 | 1.75 |
| t4 | 1 | 2.00 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 0.70 | 1.04 | 1.00 |
| t4 | 1 | 2.00 | context | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 0.60 | 0.84 | 1.23 |
| t4 | 1 | 2.00 | context | Sensitivity-guided greedy (ours) | 1010000000 | 2 | 0.00 | True | 12 | 0.65 | 0.77 | 1.35 |
| t4 | 1 | 2.00 | context | Greedy + local search | 1011100000 | 4 | 0.10 | True | 14 | 0.58 | 0.71 | 1.46 |
| t4 | 1 | 2.00 | context | Context-aware greedy (ours) | 1011111110 | 8 | 0.20 | True | 16 | 0.52 | 0.59 | 1.75 |
| t4 | 1 | 2.00 | context | Exhaustive (optimum) | 1011111110 | 8 | 0.20 | True | 1024 | 0.52 | 0.59 | 1.75 |
| t4 | 8 | 0.10 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 2.04 | 2.35 | 1.00 |
| t4 | 8 | 0.10 | context | All-INT8 | 1111111111 | 10 | 0.30 | False | 1 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 0.10 | context | Sensitivity-guided greedy (ours) | 0010111111 | 7 | -0.20 | True | 17 | 1.56 | 1.58 | 1.49 |
| t4 | 8 | 0.10 | context | Greedy + local search | 0011111111 | 8 | 0.00 | True | 20 | 1.39 | 2.36 | 1.00 |
| t4 | 8 | 0.10 | context | Context-aware greedy (ours) | 0011111111 | 8 | 0.00 | True | 20 | 1.39 | 2.36 | 1.00 |
| t4 | 8 | 0.10 | context | Exhaustive (optimum) | 0011111111 | 8 | 0.00 | True | 1024 | 1.39 | 2.36 | 1.00 |
| t4 | 8 | 0.20 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 2.04 | 2.35 | 1.00 |
| t4 | 8 | 0.20 | context | All-INT8 | 1111111111 | 10 | 0.30 | False | 1 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 0.20 | context | Sensitivity-guided greedy (ours) | 0010111111 | 7 | -0.20 | True | 17 | 1.56 | 1.58 | 1.49 |
| t4 | 8 | 0.20 | context | Greedy + local search | 0111111111 | 9 | 0.20 | True | 28 | 1.28 | 2.22 | 1.06 |
| t4 | 8 | 0.20 | context | Context-aware greedy (ours) | 0111111111 | 9 | 0.20 | True | 20 | 1.28 | 2.22 | 1.06 |
| t4 | 8 | 0.20 | context | Exhaustive (optimum) | 1111101011 | 8 | 0.20 | True | 1024 | 1.26 | 1.25 | 1.89 |
| t4 | 8 | 0.30 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 2.04 | 2.35 | 1.00 |
| t4 | 8 | 0.30 | context | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 0.30 | context | Sensitivity-guided greedy (ours) | 0010111111 | 7 | -0.20 | True | 17 | 1.56 | 1.58 | 1.49 |
| t4 | 8 | 0.30 | context | Greedy + local search | 1111111111 | 10 | 0.30 | True | 20 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 0.30 | context | Context-aware greedy (ours) | 1111111111 | 10 | 0.30 | True | 20 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 0.30 | context | Exhaustive (optimum) | 1111111111 | 10 | 0.30 | True | 1024 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 0.50 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 2.04 | 2.35 | 1.00 |
| t4 | 8 | 0.50 | context | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 0.50 | context | Sensitivity-guided greedy (ours) | 0010111111 | 7 | -0.20 | True | 17 | 1.56 | 1.58 | 1.49 |
| t4 | 8 | 0.50 | context | Greedy + local search | 1111111111 | 10 | 0.30 | True | 20 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 0.50 | context | Context-aware greedy (ours) | 1111111111 | 10 | 0.30 | True | 20 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 0.50 | context | Exhaustive (optimum) | 1111111111 | 10 | 0.30 | True | 1024 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 1.00 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 2.04 | 2.35 | 1.00 |
| t4 | 8 | 1.00 | context | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 1.00 | context | Sensitivity-guided greedy (ours) | 0010111111 | 7 | -0.20 | True | 17 | 1.56 | 1.58 | 1.49 |
| t4 | 8 | 1.00 | context | Greedy + local search | 1111111111 | 10 | 0.30 | True | 20 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 1.00 | context | Context-aware greedy (ours) | 1111111111 | 10 | 0.30 | True | 20 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 1.00 | context | Exhaustive (optimum) | 1111111111 | 10 | 0.30 | True | 1024 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 2.00 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 2.04 | 2.35 | 1.00 |
| t4 | 8 | 2.00 | context | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 2.00 | context | Sensitivity-guided greedy (ours) | 0010111111 | 7 | -0.20 | True | 17 | 1.56 | 1.58 | 1.49 |
| t4 | 8 | 2.00 | context | Greedy + local search | 1111111111 | 10 | 0.30 | True | 20 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 2.00 | context | Context-aware greedy (ours) | 1111111111 | 10 | 0.30 | True | 20 | 0.98 | 1.76 | 1.33 |
| t4 | 8 | 2.00 | context | Exhaustive (optimum) | 1111111111 | 10 | 0.30 | True | 1024 | 0.98 | 1.76 | 1.33 |
| t4 | 32 | 0.10 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 6.69 | 6.66 | 1.00 |
| t4 | 32 | 0.10 | context | All-INT8 | 1111111111 | 10 | 0.30 | False | 1 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 0.10 | context | Sensitivity-guided greedy (ours) | 0010111111 | 7 | -0.20 | True | 17 | 5.05 | 5.10 | 1.31 |
| t4 | 32 | 0.10 | context | Greedy + local search | 0011111111 | 8 | 0.00 | True | 20 | 4.32 | 4.32 | 1.54 |
| t4 | 32 | 0.10 | context | Context-aware greedy (ours) | 0011111111 | 8 | 0.00 | True | 20 | 4.32 | 4.32 | 1.54 |
| t4 | 32 | 0.10 | context | Exhaustive (optimum) | 0011111111 | 8 | 0.00 | True | 1024 | 4.32 | 4.32 | 1.54 |
| t4 | 32 | 0.20 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 6.69 | 6.66 | 1.00 |
| t4 | 32 | 0.20 | context | All-INT8 | 1111111111 | 10 | 0.30 | False | 1 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 0.20 | context | Sensitivity-guided greedy (ours) | 0010111111 | 7 | -0.20 | True | 17 | 5.05 | 5.10 | 1.31 |
| t4 | 32 | 0.20 | context | Greedy + local search | 0111111111 | 9 | 0.20 | True | 28 | 4.05 | 4.18 | 1.59 |
| t4 | 32 | 0.20 | context | Context-aware greedy (ours) | 0111111111 | 9 | 0.20 | True | 20 | 4.05 | 4.18 | 1.59 |
| t4 | 32 | 0.20 | context | Exhaustive (optimum) | 1111101011 | 8 | 0.20 | True | 1024 | 3.71 | 3.90 | 1.71 |
| t4 | 32 | 0.30 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 6.69 | 6.66 | 1.00 |
| t4 | 32 | 0.30 | context | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 0.30 | context | Sensitivity-guided greedy (ours) | 0010111111 | 7 | -0.20 | True | 17 | 5.05 | 5.10 | 1.31 |
| t4 | 32 | 0.30 | context | Greedy + local search | 1111111111 | 10 | 0.30 | True | 20 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 0.30 | context | Context-aware greedy (ours) | 1111111111 | 10 | 0.30 | True | 20 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 0.30 | context | Exhaustive (optimum) | 1111111111 | 10 | 0.30 | True | 1024 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 0.50 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 6.69 | 6.66 | 1.00 |
| t4 | 32 | 0.50 | context | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 0.50 | context | Sensitivity-guided greedy (ours) | 0010111111 | 7 | -0.20 | True | 17 | 5.05 | 5.10 | 1.31 |
| t4 | 32 | 0.50 | context | Greedy + local search | 1111111111 | 10 | 0.30 | True | 20 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 0.50 | context | Context-aware greedy (ours) | 1111111111 | 10 | 0.30 | True | 20 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 0.50 | context | Exhaustive (optimum) | 1111111111 | 10 | 0.30 | True | 1024 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 1.00 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 6.69 | 6.66 | 1.00 |
| t4 | 32 | 1.00 | context | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 1.00 | context | Sensitivity-guided greedy (ours) | 0010111111 | 7 | -0.20 | True | 17 | 5.05 | 5.10 | 1.31 |
| t4 | 32 | 1.00 | context | Greedy + local search | 1111111111 | 10 | 0.30 | True | 20 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 1.00 | context | Context-aware greedy (ours) | 1111111111 | 10 | 0.30 | True | 20 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 1.00 | context | Exhaustive (optimum) | 1111111111 | 10 | 0.30 | True | 1024 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 2.00 | context | All-FP16 | 0000000000 | 0 | 0.00 | True | 1 | 6.69 | 6.66 | 1.00 |
| t4 | 32 | 2.00 | context | All-INT8 | 1111111111 | 10 | 0.30 | True | 1 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 2.00 | context | Sensitivity-guided greedy (ours) | 0010111111 | 7 | -0.20 | True | 17 | 5.05 | 5.10 | 1.31 |
| t4 | 32 | 2.00 | context | Greedy + local search | 1111111111 | 10 | 0.30 | True | 20 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 2.00 | context | Context-aware greedy (ours) | 1111111111 | 10 | 0.30 | True | 20 | 2.80 | 2.91 | 2.29 |
| t4 | 32 | 2.00 | context | Exhaustive (optimum) | 1111111111 | 10 | 0.30 | True | 1024 | 2.80 | 2.91 | 2.29 |
