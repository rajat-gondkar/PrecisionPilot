# PrecisionPilot — Project Documentation

*Living technical documentation and report source. Updated at the end of every project phase.*

**Status:** All phases are implemented. **T4 run 3** measures PrecisionPilot end to end on a Kaggle
Tesla T4 (§7.5.1, §7.6.1, §7.7). The earlier runs 1–2, which motivated the rework, are kept as
labelled history. The RTX 3050 Ti run is pending.

---

## Table of contents
0. [At a glance](#0-at-a-glance)
1. [Introduction](#1-introduction)
2. [Problem statement and claim](#2-problem-statement-and-claim)
3. [Related work and novelty positioning](#3-related-work-and-novelty-positioning)
4. [System overview](#4-system-overview)
5. [Method](#5-method)
6. [Experimental setup](#6-experimental-setup)
7. [Experiments and results](#7-experiments-and-results)
8. [Limitations](#8-limitations)
9. [Reproduction guide](#9-reproduction-guide)
10. [Testing](#10-testing)
11. [Project log](#11-project-log)
12. [References](#12-references)

---

## 0. At a glance

**The question.** A ResNet-18 can run each of its 10 blocks in FP16 or in INT8. INT8 halves the
size of weights and activations and is often faster, but not everywhere, and it can cost accuracy.
That gives 2^10 = 1,024 layouts. *Can we find a fast layout that stays within an accuracy budget
without testing all of them?*

**PrecisionPilot in four steps** (§5.6):

| Step | What it does | Cost |
|---|---|---|
| 1. **Scan** | Put one block at a time in INT8 and measure how much the output changes: KL divergence from FP32 plus accuracy drop, on 5,000 validation images | 11 accuracy checks |
| 2. **Predict** | A latency model fitted to about 60 real TensorRT engines predicts any layout's speed, including the cost of every FP16↔INT8 switch | ~60 engine builds per batch size, no accuracy checks |
| 3. **Search** | From all-FP16, repeatedly switch the block with the best *predicted speed gain per unit of output change*, while accuracy stays within the budget | ~5–10 checks |
| 4. **Verify** | Time the pick and the model's next-fastest feasible layouts (5 in total) on real engines and keep the fastest *measured* one | ≤ 30 checks + 5 engines |

**Headline results** *(Tesla T4, TensorRT 10.16, run 3; every time is a real engine)*:

| Batch | all-FP16 | all-INT8 | Original method | **PrecisionPilot** | PrecisionPilot GPU memory vs FP16 |
|---|---|---|---|---|---|
| 1 | 1.04 ms | 0.85 ms (1.22×) | 1.04 ms (1.00×) | **0.52 ms (1.98×)** | 38 MB, ±0% |
| 8 | 2.07 ms | 1.75 ms (1.18×) | 1.35 ms (1.53×) | **1.29 ms (1.61×)** | 40 MB, −27% |
| 32 | 6.75 ms | 3.03 ms (2.23×) | 4.51 ms (1.50×) | **3.03 ms (2.23×)** | 75 MB, −43% |

*(1 pp budget. At the tight 0.1 pp budget all-INT8 is not allowed, and PrecisionPilot still
reaches 1.98× / 1.59× / 2.04×.)*

- **Speed:** PrecisionPilot is the fastest or tied for fastest in **17 of 18** settings (3 batch
  sizes × 6 budgets). At batch 1 the original method keeps everything in FP16, because every
  block is slower in INT8 when timed alone. PrecisionPilot finds a layout twice as fast.
- **Step 4 earns its place:** timing the shortlist changed the final answer in 10 of 18 settings.
  It made the result 10% faster at batch 1 and 26–29% faster at batch 8 than the search's own
  pick.
- **Search cost:** 18–25 accuracy checks (50 at the 0.1 pp budget) instead of 1,024. The search
  always reached the latency model's optimum. Random search given as many checks lands 15–40%
  slower on average.
- **Memory:** run-time GPU memory falls by 27% at batch 8 and 43% at batch 32, and weights by
  44–49%.
- **Accuracy:** every measured layout is within 0.02 pp of FP32 on 5,000 held-out test images
  (most are slightly above it). Real TensorRT INT8 accuracy matches the simulation within 0.10 pp
  over 32 engines.
- **The layout depends on batch size:** at batch 1 the stem, `layer1.0` and the head stay FP16; at
  batch 8 only `layer3.1` does; at batch 32 everything is INT8.

**What did not work** *(kept in the report)*:
- Per-block timings do not add up: the additive table is off by 16–60% on average and up to
  113%. The context-aware model is off by 1.6–6.4% on layouts it never saw.
- **One loss:** batch 8 at a 0.2 pp budget. All five shortlisted layouts were predicted at about
  1.0 ms but measured 1.75–2.0 ms, so PrecisionPilot (1.75 ms) lost to the original method
  (1.35 ms). Step 4 only helps if at least one good layout reaches the shortlist.
- INT8 is close to free for this model: the worst of all 1,024 layouts loses only 0.28 pp. Only
  the 0.1 and 0.2 pp budgets exclude anything, which is why they were added (§6.1).

**Does it use less normal RAM (host memory)?** No. Loading an engine increases the process's
RAM by **0 MB** for 210 of 213 engines and by at most 2.5 MB for the rest, whatever the layout.
Weights and activations live on the GPU, and precision changes GPU memory, not RAM (§7.7).

**Figures** (`results/figures/`, one question each, §7.2): 1 which blocks INT8 disturbs ·
2 checks needed to get near the optimum · 3 the chosen layout per batch size · 4 why per-block
timings mislead · 5 run-time GPU memory · 6 measured speed-up per method.

**Demo:** `python -m precisionpilot demo` (§7.8) lets you toggle blocks, replay the search step by
step, compare batch sizes and memory, and classify your own image.

## 1. Introduction

Neural networks can execute in several numeric formats. FP32 is the accuracy reference; FP16
halves memory traffic and uses Tensor Cores; INT8 maps values to 8-bit integers through a scale
(and optional zero point) and is usually the smallest and often the fastest format. Lower
precision is not uniformly harmful: some layers (typically the first and the last) are fragile,
while others tolerate INT8 with negligible accuracy loss. Whether INT8 is *faster* also depends
on the hardware, the operator, the tensor sizes and the batch size.

**PrecisionPilot** is a lightweight framework that decides, per unit of a pretrained network,
whether that unit runs in INT8 or FP16, so that inference latency is minimised subject to a
user-defined accuracy-loss budget. The decision is made by a **sensitivity-guided greedy search**
that needs on the order of tens of accuracy evaluations, compared with 2^N for exhaustive search.

## 2. Problem statement and claim

- Running everything in high precision wastes memory and time.
- Running everything in INT8 can hurt accuracy badly.
- Exhaustively testing per-layer combinations grows as 2^N.
- The best configuration depends on batch size and GPU.

**Central question.** Can a cheap, sensitivity-guided search find mixed-precision
configurations that stay within an accuracy budget, with far fewer evaluations than brute-force
or random search, while adapting to batch size and hardware?

**Claim tested.** *A sensitivity-guided search finds mixed-precision configurations within the
accuracy budget using far fewer evaluations than brute-force or random search, and the best
configuration depends on batch size and GPU.*

### Scope
| Included | Excluded |
|---|---|
| ResNet-18 (ImageNet-pretrained, fine-tuned on CIFAR-10 at 224 px) | Quantization-aware training |
| Two precisions per unit: FP16 / INT8 (FP32 = accuracy reference) | Runtime/dynamic precision switching |
| Post-training quantization only | Energy measurement |
| Offline selection per (model, GPU, batch size) | Large models (ResNet-50+, transformers) |
| Batch sizes 1, 8, 32; GPUs RTX 3050 Ti (main) and Tesla T4 | Many-tool comparisons |

## 3. Related work and novelty positioning

*Literature check performed at project start (Phase 0), as recommended by the outline.*

### 3.1 Quantization fundamentals
- **Jacob et al. (2018)** introduced the integer-arithmetic-only inference scheme
  (scale + zero point, quantized training) used by most deployment stacks.
- **Krishnamoorthi (2018)** is the standard practical whitepaper: per-channel weight
  quantization, post-training quantization (PTQ) vs quantization-aware training (QAT), and the
  observation that per-channel symmetric weights + per-tensor activations keep CNNs close to FP32.
- **Wu et al. (NVIDIA, 2020)**, *Integer Quantization for Deep Learning Inference: Principles
  and Empirical Evaluation*, give the TensorRT-oriented recipe (symmetric, per-channel weights,
  calibrated activations: max / entropy / percentile) and use **partial quantization**: a
  per-layer sensitivity analysis after which the most sensitive layers are left in higher
  precision until the accuracy target is met. **This is the closest prior work to PrecisionPilot**
  and the reason our contribution is framed around *latency-aware* scoring, search cost and
  hardware/batch awareness rather than sensitivity analysis itself.

### 3.2 Mixed-precision search
| Work | Sensitivity / search signal | Cost of search | Hardware in the loop? |
|---|---|---|---|
| DNAS (Wu et al., 2018) | Differentiable NAS over bit-widths | Training a supernet | Indirect (cost proxy) |
| HAQ (Wang et al., CVPR 2019) | Reinforcement learning agent | Many episodes, fine-tuning | **Yes**, latency/energy from hardware simulator or measurement |
| HAWQ (Dong et al., ICCV 2019) | Top Hessian eigenvalue per block | Hessian computation | No |
| HAWQ-V2 (Dong et al., NeurIPS 2020) | Average Hessian trace; Pareto-frontier selection | Hessian trace estimation | No (model-size constraint) |
| HAWQ-V3 (Yao et al., ICML 2021) | Hessian + integer linear programming (ILP) | ILP solve | **Yes**, measured TVM latency on T4 |
| ZeroQ (Cai et al., CVPR 2020) | Data-free, distilled data; Pareto frontier from per-layer sensitivity | Cheap | No (size constraint) |
| BRECQ (Li et al., ICLR 2021) | Block reconstruction PTQ; genetic algorithm for mixed precision | Reconstruction + GA | Uses a hardware cost model |
| Tool-based accuracy-aware tuning (e.g. Intel Neural Compressor, NVIDIA TensorRT Model Optimizer / Polygraphy) | Per-op fallback to higher precision until an accuracy criterion is met | Moderate | Partially |

### 3.3 What is (and is not) new here
FP32/FP16/INT8 comparison with a threshold selector is already common in deployment tools.
Per-layer sensitivity analysis and mixed-precision search are well studied (HAWQ, HAQ, ZeroQ,
NVIDIA partial quantization). PrecisionPilot does **not** claim a new field or a new idea.

The defensible contribution is a **lightweight, practical, accuracy-constrained method** with:
1. **Latency-aware scoring** — units are ranked by *measured latency saved per accuracy point
   lost* on the target GPU and batch size, not by sensitivity alone (unlike partial
   quantization or HAWQ-V1/V2);
2. **Low and reported search cost** — number of evaluations and wall-clock time vs random search
   at an equal evaluation budget and vs exhaustive search;
3. **Measured gap to the exhaustive optimum** — the 10-unit granularity makes the full 2^10
   space enumerable, so optimality is measured instead of assumed;
4. **Batch-size and GPU awareness** — the same procedure on two GPUs and three batch sizes,
   showing whether and how the selected configuration shifts.

> Safe wording: *"A lightweight, accuracy-constrained mixed-precision selection framework using
> sensitivity-guided search, evaluated against random and exhaustive search across batch sizes
> and GPUs."*

## 4. System overview

```
fine-tuned ResNet-18 ──► 10-unit view ──► INT8 calibration (1,000 images)
                                   │
       ┌───────────────────────────┴────────────────────────────┐
 accuracy (fake-quant, 5,000 val images)        latency (TensorRT engines, per GPU × batch)
 1. Scan: KL + drop per unit                    2. Predict: context-aware model (~60 engines)
       └───────────────────────────┬────────────────────────────┘
                 3. Search: KL-ranked dynamic greedy within the budget
                                   │
                 4. Verify: time the pick + 4 next-fastest feasible layouts
                                   │
        final layout ──► held-out test accuracy · measured latency · GPU memory
```

The accuracy side runs once (it does not depend on the GPU); the latency side runs on every GPU.

## 5. Method

### 5.1 Model and unit grouping (`src/precisionpilot/model.py`)
The model is the torchvision ResNet-18 with ImageNet weights, with its FC layer replaced by a
10-class head and fine-tuned on CIFAR-10 upscaled to 224×224. `UnitResNet` views it as **10
units**, each of which receives one precision:

| # | Unit | Contents | Input shape (batch 1) |
|---|---|---|---|
| 0 | `stem` | conv1 7×7/2 + BN + ReLU + maxpool | 3×224×224 |
| 1–2 | `layer1.0`, `layer1.1` | BasicBlock, 64 ch | 64×56×56 |
| 3–4 | `layer2.0`, `layer2.1` | BasicBlock, 128 ch (2.0 has a downsample) | 64×56×56 / 128×28×28 |
| 5–6 | `layer3.0`, `layer3.1` | BasicBlock, 256 ch (3.0 has a downsample) | 128×28×28 / 256×14×14 |
| 7–8 | `layer4.0`, `layer4.1` | BasicBlock, 512 ch (4.0 has a downsample) | 256×14×14 / 512×7×7 |
| 9 | `head` | global avgpool + FC 512→10 | 512×7×7 |

A configuration is a 10-bit string, written unit 0 first (`0` = FP16, `1` = INT8). For
example, `0111111110` keeps the stem and head in FP16. That gives 2^10 = 1,024
configurations, few enough to enumerate exhaustively as ground truth.

### 5.2 Fine-tuning (`src/precisionpilot/train.py`)
- SGD with Nesterov momentum 0.9, lr 0.01, weight decay 5e-4, label smoothing 0.1 and batch
  size 128.
- 5% linear warm-up, then a cosine decay, for 8 epochs. AMP (FP16 autocast + GradScaler) is
  used on CUDA.
- Augmentation: random crop with 4 px reflect padding and horizontal flip at 32×32, then a
  bilinear upscale to 224 and ImageNet normalisation.
- Augmentation and the upscale run **on the GPU, per batch**. The dataset sits in memory as
  uint8 arrays, so no DataLoader worker processes are needed. That avoids Windows `spawn`
  problems and the CPU resizing bottleneck.
- Training is monitored on the `spare` split, which comes from CIFAR train. Validation and test
  never influence training decisions.
- Training runs on a Kaggle T4 (`notebooks/kaggle_01_finetune.ipynb`).

### 5.3 Simulated INT8 quantization (`quant/`, `precision.py`)
- **BN folding.** Every Conv+BN pair is folded into a single conv with a bias before
  quantization, as TensorRT does. The folded network matches the original to within ~1e-6.
- **Weights.** Per output channel, symmetric, zero point 0, with scale
  `s_c = max|W_c| / 127`. The scales are precomputed once, so the ONNX export carries
  *constant* Q/DQ scales; TensorRT rejects scales computed inside the graph.
- **Activations.** Per tensor, symmetric, with `s = amax / 127`. `amax` is calibrated on
  1,000 calibration images, using `percentile` (the default: mean over batches of the
  99.99th percentile of |x|) or `minmax`.
- **Integer range.** [-128, 127], via `torch.fake_quantize_per_{tensor,channel}_affine`.
  These ops export to ONNX `QuantizeLinear`/`DequantizeLinear` with an int8 zero point.
- **Quantizer placement.** Quantizers sit on the inputs of every conv/linear, plus one on the
  residual branch of each BasicBlock so TensorRT can fuse the add into the INT8 conv.
  Quantizers that see the same tensor with the same scale are merged by the exporter.
- **Calibration is configuration-independent.** Ranges are measured on the FP32 graph, as
  TensorRT calibration does, so a single calibration serves all 1,024 configurations.
- **Mixed-precision execution.** `MixedPrecisionModel` pre-builds an FP16 copy and a
  fake-INT8 copy of every unit, so switching configuration costs nothing.
  - An FP16 unit runs with half-precision weights and activations.
  - An INT8 unit takes an FP32 input, runs fake-quantized math and emits an FP16 output.
    This mirrors TensorRT, where INT8 kernels accumulate in INT32 and hand FP16 tensors to
    their FP16 neighbours.
- **Recipe ablation (`quant.weight_granularity`, `quant.act_method`).** The *careful* recipe
  above (per-channel weights, percentile activations) is used everywhere. A *naive* recipe (one
  weight scale per layer, min/max activation ranges) is evaluated as an ablation
  (`recipe_ablation.csv`). It tests whether the model's robustness to INT8 is a property of the
  model or of the recipe.
- **CPU-only FP16 emulation.** CPU half-precision convolutions are very slow, so CPU runs
  (smoke runs and tests) use FP32 compute with FP16-rounded weights and unit outputs.
  CUDA and MPS run native FP16.

### 5.4 ONNX export for TensorRT (`export/onnx_export.py`)
`export_config` writes the full model for any configuration: plain FP32 graph for the FP16
units, with Q/DQ pairs around the INT8 units. `export_unit` writes a single unit at a fixed
input shape. Building with TensorRT's FP16 and INT8 flags then gives exactly the requested
per-unit precisions (*explicit quantization*, the TensorRT 10 path).

### 5.5 Latency measurement (`latency/`)
- **Timing protocol.** Warm-up runs, then N timed runs with one CUDA-event pair per run. The
  median and p95 are reported, plus throughput (images/s at the median), with an optional
  cooldown between measurements.
- **Backends:**
  - `trt`: TensorRT 10. Engines are built from the ONNX exports and cached in
    `.engine_cache/`, with buffers allocated by PyTorch. Build details that matter:
    - The FP16 builder flag is always on. The **INT8 flag is set only when the graph contains
      Q/DQ nodes**: with the flag on but no Q/DQ nodes and no calibrator, TensorRT 10 refuses to
      build ("Calibration failure occurred with no scaling factors detected"). This was found
      on the first Kaggle run and fixed.
    - Engine inputs and outputs are **FP16 (linear)**, matching the FP16 tensors that flow
      between units in the simulation, so a unit engine does not pay FP32↔FP16 casts at its
      boundaries (which would inflate the summed per-unit latencies). If TensorRT rejects FP16
      I/O on the very first build, the backend falls back to FP32 I/O for the whole run and
      records it in the lookup table's `notes` column (`trt=<version> io=fp16|fp32`).
  - `torch`: CUDA FP16 sanity check. Its INT8 timings are only the simulation and are never
    reported as INT8 latency.
  - `mock`: deterministic analytic model for machines without CUDA, with Ampere-like and
    Turing-like profiles. It models FLOPs/throughput, launch overhead, INT8 fixed costs, a
    fusion discount and a reformat cost at FP16↔INT8 boundaries, so the additive estimate
    has a realistic, non-zero error.
- **Lookup table (`lut.py`).** Each unit is measured alone in FP16 and INT8 for each batch
  size, and a config's latency is estimated as the sum of its units' median latencies:
  `L̂(c) = Σ_u t_u(c_u, b)`. `verify_configs` measures selected configurations end to end and
  reports `error % = (L̂ − L) / L`.

#### 5.5.0 Memory metrics
Four memory numbers are reported for every configuration:
- `model_mb`: **weights**, computed exactly as 2 bytes per parameter for FP16 units and 1 byte for
  INT8 units (BatchNorm folded; per-channel INT8 scales add about 0.1% and are ignored). It is
  hardware independent and is stored with every search result.
- `engine_mb`: size of the serialized TensorRT engine (weights plus engine metadata).
- `activation_memory_mb`: TensorRT's per-execution-context scratch memory for activations,
  which scales with batch size.
- `gpu_footprint_mb`: **measured** drop in free GPU memory after deserializing the engine,
  creating its context, allocating the I/O buffers and running it once, taken with
  `torch.cuda.mem_get_info`. This is what the model occupies on the device on top of the CUDA context.
- `host_ram_mb`: increase in the process's resident host memory (RSS, via `psutil`) over the same
  steps. It is recorded to answer whether normal RAM depends on the layout. It is not expected to,
  because weights and activations live on the GPU.

#### 5.5.1 Context-aware latency model (`latency/context.py`)
The additive lookup table assumes a unit costs the same in a full engine as alone. The first T4 run
showed it does not (§7.6): a unit timed alone pays an FP16↔INT8 conversion at both ends, while in a
real engine neighbouring INT8 units keep the tensor in INT8 and share one conversion. The table
therefore overestimates INT8-heavy configurations by up to +107%.

The context-aware model keeps the table's structure and adds boundary costs. With virtual FP16
neighbours before the first and after the last unit, for a configuration `c` (`c_u = 1` for INT8):

`L(c) = Σ_u [ (1 − c_u)·f_u + c_u·g_u ] + Σ_k [ c_(k−1) ≠ c_k ]·h_k`

where `f_u`, `g_u` are the unit's costs in FP16 / INT8 *inside a full engine* and `h_k`
(k = 0 … N) is the cost of an FP16↔INT8 boundary at position k. A run of INT8 units pays
conversions only at its two ends. This is a linear model with 3N + 1 = 31 parameters per batch size,
fitted by **ridge regression** to full-engine latencies:
- Fitting set per batch size (56 configurations with the default 20 random ones): all-FP16, all-INT8,
  every single-unit flip in both directions, every INT8 prefix and suffix, and 20 seeded random
  configurations.
- Ridge prior: the isolated-unit table (`f`, `g`) with zero boundary costs, so scarce data degrades
  gracefully to the additive table.
- It models latency only. Accuracy still comes from real evaluations.
- Quality is judged on **held-out** configurations: verification configurations that were not in the
  fitting set are reported separately (`ctx_trained` column in `verify.csv`).
- On the mock backend (a synthetic world with the same kind of boundary effects) the held-out mean
  error falls from 2.0% to 0.2% (`tests/test_context.py`). Real T4 numbers are in §7.6.

### 5.6 Search (`search/`)

#### 5.6.1 PrecisionPilot (the proposed method)
PrecisionPilot combines four pieces that are each simple; the point is how they fit together.
1. **Scan** (`experiments/accuracy.py: run_sensitivity`). For each unit, the configuration with
   only that unit in INT8 is run on all 5,000 validation images. Per image, the scan records
   whether it is correct, the KL divergence between the FP32 and the configuration's softmax, and
   whether the top-1 class flips. Per unit it reports the accuracy drop with a 95% bootstrap
   interval (200 resamples), the mean KL and the flip rate. **KL is the ranking signal**: with
   5,000 images an accuracy drop of one unit is a handful of images, so it is mostly noise. KL
   uses the whole output distribution of every image. Its rank stability (Spearman correlation of
   the unit ranking across bootstrap resamples) is reported next to that of the accuracy drop
   (`sensitivity_stability.json`).
2. **Predict** (§5.5.1). The context-aware latency model gives any configuration's latency for
   free, including FP16↔INT8 boundary costs.
3. **Search** (`greedy.py: greedy_dynamic` with `unit_cost` = the unit's KL). Start from all-FP16.
   At each step, every FP16 unit is scored by `marginal predicted gain / max(KL_u, 1% of max KL)`
   in the *current* configuration, and the best one is tried. It is kept if the accuracy check
   passes and banned otherwise. Adjacent pairs are tried when no single flip gains anything. It
   stops when nothing gains.
4. **Verify** (`greedy.py: shortlist`, `experiments/verify.py`). The pick plus the configurations
   the model predicts to be fastest, checked in predicted-latency order until there are
   `search.shortlist_k = 5` feasible candidates. Each check is a counted evaluation, capped at 30
   extra. Layouts that put in INT8 every unit of an already-infeasible one are skipped without
   evaluation. All candidates are built as real TensorRT engines and timed, and the **fastest
   measured** one is the final answer (`analysis/compare.py: final_picks`). This step exists
   because run 2 showed the model can be wrong by up to 2× on layouts unlike its training set
   (§7.6).

The reported evaluation count for PrecisionPilot includes the scan, the search and the shortlist
checks. Random search is given the same total.

The **original method** (the plan this project started from) is `greedy-skip` under the additive
table (§5.6.2, item 3). It is kept as the main comparison.

#### 5.6.2 Building blocks and baselines
All methods share an `Evaluator`:
- It measures accuracy on validation data only.
- It counts **distinct** accuracy evaluations; repeats are cached and not charged.
- It takes latency from the lookup table, which costs no evaluation.
- It checks the budget: `drop = acc_FP32 − acc(c) ≤ budget`.

The methods:
1. **Sensitivity scan** (`sensitivity.py`). Evaluate all-FP16 and each one-unit-INT8
   configuration: 1 + 10 = 11 evaluations.
2. **Scoring.** `score_u = Δlatency_u / max(Δacc_u, ε)` with ε = 0.01 pp. Units whose INT8
   version is not faster get −∞ and are never flipped. Ties break by larger saving, then by
   unit index.
3. **Greedy** (`greedy.py`, the original method as `greedy-skip`). Start from all-FP16 and flip units in score
   order. A flip that breaks the budget is backed off, then the search either continues with
   the next unit (`greedy-skip`, the main variant) or stops (`greedy-stop`). The cost is at
   most 11 + 10 evaluations.
3b. **Dynamic greedy** (`greedy.py: greedy_dynamic`, the method used with the context-aware model).
   The static greedy ranks units once by their *isolated* saving, which goes stale when a unit's
   benefit depends on its neighbours (an INT8 stem only pays off once `layer1.0` is INT8 too). The
   dynamic variant re-scores every FP16 unit at each step by its **marginal** latency gain in the
   *current* configuration, read from the latency model (free, no evaluation), divided by its
   accuracy cost from the sensitivity scan: `gain_u / max(drop_u, ε)`. The best unit is tried and
   kept if the budget still holds, otherwise banned. If no single flip gains anything it looks one
   step ahead at adjacent **pairs** (a run of two INT8 units pays the conversion once, not twice).
   It stops when no unit or pair has a positive gain. With an additive latency model the order is
   identical to the static greedy (checked by tests).
4. **Local search** (`local_search.py`, optional). Neighbours of the current config are single
   additions and pairwise swaps. Only neighbours with lower estimated latency are evaluated,
   fastest first, and the first feasible improvement is accepted. The result is never worse
   than the start.
5. **Random search** (`random_search.py`). Distinct uniformly random configurations, given the
   **same number of evaluations** as greedy; it returns the fastest feasible one, or falls
   back to all-FP16.
6. **Exhaustive search** (`exhaustive.py`). All 1,024 configurations; this is the ground-truth
   optimum. Also provides `gap_to_optimum` and the Pareto front.

The chosen configuration's held-out test accuracy is measured afterwards and never feeds back
into selection.

## 6. Experimental setup

### 6.1 Fixed rules (decided before any results)
| Rule | Value | Where |
|---|---|---|
| Main accuracy budget | **1.0 percentage point** top-1 drop vs FP32, on the validation split | `configs/default.yaml → budget.main_pp` |
| Budget sweep (pre-registered) | 0.5, 1.0, 2.0 pp | `budget.sweep_pp` |
| Supplementary budgets (**post-hoc**) | 0.1, 0.2, 0.3 pp | `budget.extra_pp` |
| Batch sizes | 1, 8, 32 | `latency.batch_sizes` |
| Timing | 20 warm-up runs, 100 timed runs, median + p95 reported, 1 s cooldown | `latency.*` |
| Random seed | 42 | `seed` |
| Selection data | validation split only; the test split is used only for final reporting | — |
| Search / exhaustive accuracy | 5,000 images (= all of `val`; was 1,000 up to run 2) | `data.n_val_subset` |
| Engines timed in step 4 | 5 per (batch size, budget) | `search.shortlist_k` |

**Why there are supplementary budgets.** The pre-registered budgets and the main budget were set
before any result existed and are unchanged. After the first accuracy run showed that *every*
configuration is within budget at 1 pp and 2 pp (§7.5), the accuracy constraint cannot influence
the choice there. Three tighter budgets (0.1, 0.2, 0.3 pp) were therefore **added afterwards**, so
the constrained search can actually be tested. They are tagged `budget_kind = supplementary` in
every results table and are always reported separately from the pre-registered ones; nothing
pre-registered was removed or changed.

### 6.2 Data splits
The splits are stratified by class, use seed 42, and are stored in `data/splits.json`, which
is committed so that every machine uses identical indices (`src/precisionpilot/data.py`).

| Split | Source | Size | Used for |
|---|---|---|---|
| `finetune` | CIFAR-10 train | 48,000 | fine-tuning |
| `calib` | CIFAR-10 train | 1,000 (100/class) | INT8 activation calibration |
| `spare` | CIFAR-10 train | 1,000 | monitoring during fine-tuning |
| `val` | CIFAR-10 test | 5,000 | sensitivity scan (Experiment 1) |
| `val_subset` | all of `val` from run 3 on (first 1,000, stratified, up to run 2) | 5,000 | all searches + the exhaustive accuracy table |
| `test` | CIFAR-10 test | 5,000 | **final reported numbers only** |

`val` and `test` are disjoint, and `calib`/`spare` are excluded from fine-tuning.

### 6.3 Hardware and software
*(Exact versions recorded from `env-check` output once GPU runs happen.)*

| Machine | GPU | Role |
|---|---|---|
| Windows laptop | NVIDIA RTX 3050 Ti Laptop, 4 GB, Ampere (sm_86) | Primary latency benchmark |
| Kaggle | NVIDIA Tesla T4, 16 GB, Turing (sm_75) | Training, exhaustive accuracy table, second GPU |
| MacBook | Apple Silicon (MPS) | Development, tests, demo |

## 7. Experiments and results

### 7.1 How the experiments are run (`src/precisionpilot/experiments/`)
Accuracy does not depend on the GPU, but latency does. The work is therefore split into an
accuracy stage that runs once and a latency stage that runs on every GPU:

| Stage | Module | Runs on | Outputs |
|---|---|---|---|
| `run-accuracy` | `experiments/accuracy.py` | Kaggle T4 | `results/accuracy/reference.json` (FP32 / all-FP16 / all-INT8 on val_subset, val and test, plus seconds per evaluation), `accuracy_table.csv` (all 1,024 configs on val_subset), `sensitivity.csv` + `sensitivity_stability.json` (Experiment 1: drop with bootstrap CI, KL, flip rate, rank stability), `recipe_ablation.csv` (careful vs naive INT8) |
| `run-gpu` | `experiments/pipeline.py`, `search_suite.py`, `verify.py` | RTX 3050 Ti and T4 | `results/<gpu>/lut.csv`, `ctx_train.csv` + `ctx_model.csv` (context-aware latency model; `ctx_train.csv` also carries memory for every fitted engine), `search_results.csv`, `shortlist.csv` (PrecisionPilot step 4 candidates), `random_curve.csv`, `verify.csv`, `engine_accuracy.csv`; `results/accuracy/final_test.csv` |
| `report` | `analysis/report.py` | anywhere | `results/figures/*.png`, `results/tables/*.md / .csv` |

**Exhaustive accuracy table (prefix-tree evaluation).**
- Configurations that share their first *k* unit precisions also share the activations after
  unit *k*. A depth-first walk over the binary prefix tree therefore costs
  2 + 4 + … + 2^10 = 2,046 unit forwards per batch, instead of 10 × 1,024 = 10,240.
- The walk and the normal forward pass use the same `run_unit` code path, so the table gives
  **exactly** the accuracy a direct evaluation would; `tests/test_experiments.py` checks this.

**How search cost is charged.**
- Every search replays accuracies from this table, but is still charged one evaluation per
  distinct configuration it queries.
- Reported search time is *evaluations × measured seconds per evaluation* (`sec_per_eval` in
  `reference.json`).
- The searches make exactly the same decisions they would make running the model live.

**Two latency models.** Every method is run once under the additive lookup table and once under
the context-aware model; rows carry a `latency_model` column (`additive` | `context`) and the main
figures use `context` when present. Search accuracy decisions are identical in both; only the latency
model differs, which isolates its effect. The context model's fitting needs about 56 extra full-engine
builds per batch size (`latency.context_random` controls the random part, `latency.context_model`
switches the whole step off).

**Search suite (Experiments 2–5).**
- For each GPU × batch size {1, 8, 32} × budget {0.5, 1, 2 pp pre-registered; 0.1, 0.2, 0.3 pp
  supplementary}, the suite runs: all-FP16, all-INT8, **PrecisionPilot** (`pilot`, with its
  shortlist), greedy-skip (static), greedy-stop, greedy-skip + local search, greedy-dyn (dynamic,
  accuracy-ranked), random search (20 seeds, each with the same number of evaluations as
  PrecisionPilot) and exhaustive search.
- It records the configuration, validation accuracy, drop vs FP32, estimated latency, speedup
  over all-FP16, gap to the optimum, number of evaluations and estimated search time.
- `random_curve.csv` records random search's mean, std and median gap to the optimum at 5 …
  1,024 evaluations; this feeds the main chart.

**Verification (Experiment 6).**
- For each batch size, the configurations worth reporting are built as full TensorRT engines
  and timed: all-FP16, all-INT8, every PrecisionPilot shortlist candidate, and the picks of
  greedy-skip, greedy-dyn and exhaustive search at each budget.
- Measured median and p95 latency, throughput, engine size and activation memory are compared
  with the lookup-table estimate.
- The same engines are also run on the test split, giving **real** INT8 accuracy
  (`engine_accuracy.csv`) alongside the simulated test accuracy (`final_test.csv`).

### 7.2 Figures (`src/precisionpilot/analysis/`)
Six figures, each answering one question. `precisionpilot report` regenerates all of them, plus
the tables, from the result CSVs.

| Figure | File | Question |
|---|---|---|
| 1 | `fig1_sensitivity.png` | Which blocks does INT8 disturb? KL divergence and accuracy drop (95% CI) per block, with rank stability in the subtitle |
| 2 | `fig2_search_cost_<gpu>.png` | How many accuracy checks are needed to get near the optimum? Random search (mean ± spread) vs PrecisionPilot, the original method and exhaustive search, at the tightest budget |
| 3 | `fig3_layouts_<gpu>.png` | Which layout does PrecisionPilot choose at each batch size, and how fast is it (measured)? |
| 4 | `fig4_latency_model_<gpu>.png` | Why can't per-block timings just be added up? Predicted vs measured latency for the additive table and the context-aware model (held-out layouts) |
| 5 | `fig5_memory_<gpu>.png` | How much run-time GPU memory is saved? Footprint by batch size, and a weights / activations / buffers breakdown |
| 6 | `fig6_speedups_<gpu>.png` | Measured speed-up over all-FP16 per method; hatched bars break the budget |

Tables (`results/tables/`): `headline` (the four headline methods, measured), `final_picks`
(PrecisionPilot's shortlist outcome per setting), `memory`, `latency_error` (+ summary), `summary`
(every method × GPU × batch × budget × latency model), `sensitivity`, `recipe_ablation` and
`final_test`. `story.json` collects the headline numbers for this document and the demo.

Figure style:
- One colour per method throughout: PrecisionPilot blue, original method orange, random gray,
  exhaustive green. The baselines are labelled directly.
- Layout strips always print "FP16" or "INT8" in each block, so they don't rely on colour alone.

### 7.3 Status
| # | Experiment | What it shows | Status |
|---|---|---|---|
| 1 | Per-unit sensitivity scan | Which units are fragile | **done** (§7.5) |
| 2 | Search cost vs result quality | Evaluations vs final latency (main chart) | **done on T4** (§7.6.1) |
| 3 | Accuracy budget sweep (0.5/1/2 pp, plus supplementary 0.1/0.2/0.3) | Config change with budget | **done on T4** (§7.6) |
| 4 | Batch-size variation (1/8/32) | Config change with batch size | **done on T4** (§7.6) |
| 5 | Second GPU | Hardware dependence | T4 done; RTX 3050 Ti pending |
| 6 | Latency estimation accuracy | LUT vs real TensorRT; additive vs context-aware model | **done on T4** (§7.6), both models |
| 7 | Memory: FP16 vs mixed vs INT8 | Model size, activation and GPU memory, host RAM | **done on T4** (§7.7) |
| 8 | INT8 recipe ablation | Careful vs naive post-training quantization | **done** (§7.5.1) |

### 7.4 Result: fine-tuning and FP32/FP16 baselines (Kaggle Tesla T4)
Training ran for 8 epochs (3,000 steps) with AMP and took **426 s** (~52 s per epoch). The log
is in `checkpoints/resnet18_cifar10.json`.

| Epoch | Train loss | Train acc (%) | Spare acc (%) |
|---|---|---|---|
| 1 | 0.962 | 81.66 | 95.9 |
| 2 | 0.679 | 94.44 | 95.6 |
| 3 | 0.633 | 96.27 | 95.7 |
| 4 | 0.606 | 97.44 | 96.6 |
| 5 | 0.585 | 98.35 | 96.7 |
| 6 | 0.574 | 98.73 | 97.3 |
| 7 | 0.566 | 99.05 | 97.2 |
| 8 | 0.563 | 99.18 | 97.1 |

(Training loss includes label smoothing of 0.1, which is why it stays well above zero.)

| Split | FP32 top-1 (%) | All-FP16 top-1 (%) | n |
|---|---|---|---|
| Validation | **95.86** | 95.88 | 5,000 |
| Test | **96.48** | 96.46 | 5,000 |

The target of at least 95% is met. All-FP16 matches FP32 to within ±0.02 pp, so FP16 is a
safe reference precision and the accuracy budget is effectively spent on INT8 alone.
Source: `results/baselines/baselines_t4.json`.

### 7.5 Result: INT8 accuracy on the Tesla T4 (Experiment 1 and the exhaustive table)

#### 7.5.1 Run 3: 5,000 images, KL ranking and the recipe ablation
Source: `results/accuracy/` (`run-accuracy`, 693 s on the T4). All searches and the exhaustive table
now use all 5,000 validation images (0.02 pp per image).

**Per-block sensitivity** (one block INT8, the rest FP16; `fig1_sensitivity.png`):

| Block | stem | layer1.0 | layer1.1 | layer2.0 | layer2.1 | layer3.0 | layer3.1 | layer4.0 | layer4.1 | head |
|---|---|---|---|---|---|---|---|---|---|---|
| Accuracy drop (pp) | +0.06 | +0.12 | −0.02 | +0.04 | +0.02 | 0.00 | +0.04 | −0.04 | +0.04 | 0.00 |
| 95% interval | [0.00, 0.14] | [−0.02, 0.30] | [−0.10, 0.06] | [−0.02, 0.12] | [−0.02, 0.10] | [−0.06, 0.06] | [−0.04, 0.12] | [−0.10, 0.00] | [0.00, 0.10] | [0.00, 0.00] |
| KL from FP32 (×10⁻⁴) | 1.19 | 5.70 | 0.84 | 0.78 | 0.68 | 0.99 | 1.05 | 2.06 | **10.9** | 0.22 |
| Top-1 flips (%) | 0.10 | 0.36 | 0.12 | 0.10 | 0.10 | 0.08 | 0.16 | 0.10 | 0.02 | 0.04 |

- **Every accuracy interval but one contains zero.** The accuracy drop cannot rank the blocks: its
  ranking reproduces across bootstrap resamples with a Spearman correlation of only **0.75**.
- **KL can rank them** (rank stability **0.99**). It separates the blocks by a factor of 50, with
  `layer4.1` and `layer1.0` the most disturbed and the head the least. This is the evidence for
  ranking by KL in step 1.
- KL and accuracy measure different things. `layer4.1` changes the output distribution most yet
  flips the fewest predictions (0.02%). It shifts confidence without changing the top class.

**How many layouts fit the budget** (out of 1,024, 5,000 images):

| Budget (pp) | 0 | 0.1 | 0.2 | **0.3** | **0.5** | **1.0** | **2.0** |
|---|---|---|---|---|---|---|---|
| Feasible | 249 | 656 | 965 | 1,024 | 1,024 | 1,024 | 1,024 |

The worst layout loses 0.28 pp. From 0.3 pp up, accuracy rules nothing out, and the choice is
purely about speed.

**Recipe ablation** (`recipe_ablation.csv`, all-INT8):

| Recipe | Accuracy | Drop vs FP32 | KL from FP32 | Top-1 flips |
|---|---|---|---|---|
| careful (per-channel weights, percentile activations) | 95.68 | 0.18 pp | 1.8 × 10⁻³ | 0.48% |
| naive (per-tensor weights, min/max activations) | 95.66 | 0.20 pp | 7.9 × 10⁻³ | 1.44% |

**Finding:** the naive recipe looks equally good by accuracy (0.02 pp apart) but disturbs the
output **4.4× more** by KL and flips **3× more** predictions. Its worst single block is again
`layer1.0` (0.22 pp, 1.14% flips). The model's tolerance of INT8 is therefore partly a property
of the careful recipe. Accuracy alone would have hidden this, while KL exposes it.

#### 7.5.2 Runs 1–2 (1,000 images; history)
Source: `results/accuracy/` from the first Kaggle benchmark run (`run-accuracy`, 177 s). These
numbers use the 1,000-image `val_subset` of runs 1–2; the run-3 numbers on 5,000 images are in §7.5.1.

| Precision | val_subset (n=1,000) | val (n=5,000) | test (n=5,000) |
|---|---|---|---|
| FP32 | 96.50 | 95.86 | 96.48 |
| all-FP16 | 96.50 | 95.88 | 96.48 |
| all-INT8 (simulated) | 96.20 | 95.68 | 96.64 |

**Per-unit sensitivity** (full validation split, one unit INT8, rest FP16, drop vs all-FP16):

| Unit | stem | layer1.0 | layer1.1 | layer2.0 | layer2.1 | layer3.0 | layer3.1 | layer4.0 | layer4.1 | head |
|---|---|---|---|---|---|---|---|---|---|---|
| Drop (pp) | +0.06 | +0.12 | −0.02 | +0.04 | +0.02 | 0.00 | +0.04 | −0.04 | +0.04 | 0.00 |

**Findings so far (accuracy side only, latency pending):**
- INT8 is almost free for this model. Every single-unit drop is at most 0.12 pp, and all-INT8 loses
  0.30 pp on `val_subset` (0.18 pp on `val`) and *gains* 0.16 pp on `test`.
- The usual expectation that the first and last units are the fragile ones is **not** observed
  here: the stem and head drops are 0.06 pp and 0.00 pp. With percentile-calibrated
  per-channel PTQ, ResNet-18 on CIFAR-10 is robust at every unit.
- The accuracy budget barely binds. Configurations within budget out of 1,024:

  | Budget (pp) | 0 | 0.1 | 0.2 | 0.3 | **0.5** | **1.0** | **2.0** |
  |---|---|---|---|---|---|---|---|
  | Feasible configs | 351 | 527 | 635 | 837 | 1,009 | 1,024 | 1,024 |

  At the pre-registered budgets of 1 pp and 2 pp **every** configuration is feasible, so the
  optimum there is simply the lowest-latency configuration and accuracy plays no role. Only 0.5 pp
  excludes anything (15 configurations). This is why the supplementary budgets were added (§6.1).
- The noise floor is high. On `val_subset` one image is 0.1 pp, and the standard error of a
  1,000-image accuracy near 96.5% is about 0.6 pp. Differences between configurations of a few
  tenths of a point are therefore within sampling noise, which is also why some configurations
  score *above* FP32.

Implication for the study: the sensitivity-guided method should still reach the same latency as
the exhaustive optimum cheaply, but the accuracy-constrained part of the claim can only be
tested at budgets of 0.3 pp and below. This is reported as a finding; the pre-registered budgets
are unchanged and the tighter ones are added separately and labelled (§6.1).

### 7.6 Result: Tesla T4 TensorRT study (Experiments 2–6)

#### 7.6.1 Run 3: PrecisionPilot end to end
Source: `results/t4/`, `results/tables/headline.md`, `final_picks.md`, `latency_error_summary.md`.
TensorRT 10.16 with FP16 engine I/O; `run-gpu` took 4,934 s.

**Final layouts (measured; 1 pp budget; `fig3_layouts_t4.png`, `fig6_speedups_t4.png`):**

| Batch | Search's pick → measured | **Final (fastest of 5 timed)** | Speed-up vs FP16 | Checks | Test accuracy vs FP32 |
|---|---|---|---|---|---|
| 1 | `0001111110` → 0.58 ms | `0011111110`, **0.52 ms** | **1.98×** | 18 | +0.06 pp |
| 8 | `1111111111` → 1.75 ms | `1111110111`, **1.29 ms** | **1.61×** | 23 | +0.08 pp |
| 32 | `1111111111` → 3.03 ms | same, **3.03 ms** | **2.23×** | 23 | +0.16 pp |

Across all 18 settings (3 batch sizes × 6 budgets):
- **PrecisionPilot vs the original method:** faster in 17 of 18 settings and slower in 1. At
  batch 1 it is 1.98× vs 1.00×, and at batch 32 2.23× vs 1.50×. Counting all-INT8 wherever the
  budget allows it, PrecisionPilot is the fastest or tied for fastest in the same 17.
- **Step 4 changed the answer in 10 of 18 settings:** all 6 at batch 1 (0.58 → 0.52 ms) and 4 at
  batch 8 (1.75 → 1.29 ms; 1.83 → 1.30 ms at 0.1 pp). At batch 32 the model's pick was already
  the fastest measured.
- **The one loss (batch 8, 0.2 pp).** The five candidates were predicted at 0.99–1.13 ms and all
  measured 1.75–2.0 ms. They are all near-all-INT8 layouts, which run slowly at batch 8 for a
  reason the model does not capture. The original method's `0111111110` (1.35 ms) was never in
  the shortlist. A larger *k*, or diversity in the shortlist, would likely fix this; neither has
  been tested.

**Search cost (`fig2_search_cost_t4.png`).** PrecisionPilot reached the exhaustive optimum *of
its latency model* in all 18 settings, using 18–25 checks (50 at 0.1 pp, where the shortlist
needed more checks to find five feasible layouts). Random search given the same number of checks
averages 15–40% slower than that optimum. The original static greedy is 49% slower on average,
because it ranks blocks by their isolated per-block timing.

**Latency models, held-out engines (`fig4_latency_model_t4.png`):**

| Batch | Additive: mean (max) error | Context-aware, held-out: mean (max) error |
|---|---|---|
| 1 | 19.3% (48.6%) | 6.4% (14.6%) |
| 8 | 16.5% (36.7%) | **1.6% (5.1%)** |
| 32 | 60.3% (113.2%) | **4.3% (7.0%)** |

**Real INT8 vs simulation.** On 32 distinct engines run over the 5,000 test images, TensorRT
accuracy matches the fake-quant simulation within 0.10 pp (mean 0.04 pp). Every verified layout
is between 0.20 pp above and 0.02 pp below FP32.

#### 7.6.2 Runs 1–2 (history: why the method was changed)
Source: `results/t4/`, `results/figures/`, `results/tables/`. TensorRT 10.16 on a Kaggle Tesla T4,
FP16 engine I/O (`notes` column of `lut.csv`: `trt=10.16.1.11 io=fp16`). The `run-gpu` stage took
4,906 s (second run, with the context-model training set and memory footprints; the first additive-only run took 1,007 s). Accuracy-side numbers are from §7.5 and are hardware independent; the exhaustive table and
sensitivity files were **byte-identical** across two separate Kaggle runs, so the pipeline is
deterministic.

**Per-unit latency (median ms, T4, one unit alone):**

| Unit | bs 1 FP16 | bs 1 INT8 | bs 8 FP16 | bs 8 INT8 | bs 32 FP16 | bs 32 INT8 |
|---|---|---|---|---|---|---|
| stem | 0.054 | 0.071 | 0.254 | 0.345 | 1.437 | 2.113 |
| layer1.0 | 0.041 | 0.061 | 0.213 | 0.178 | 1.227 | 0.778 |
| layer1.1 | 0.041 | 0.055 | 0.213 | 0.175 | 1.252 | 1.031 |
| layer2.0 | 0.042 | 0.062 | 0.155 | 0.128 | 0.711 | 0.437 |
| layer2.1 | 0.041 | 0.051 | 0.156 | 0.115 | 0.599 | 0.376 |
| layer3.0 | 0.049 | 0.064 | 0.135 | 0.105 | 0.418 | 0.313 |
| layer3.1 | 0.047 | 0.064 | 0.147 | 0.116 | 0.638 | 0.350 |
| layer4.0 | 0.089 | 0.096 | 0.158 | 0.137 | 0.531 | 0.269 |
| layer4.1 | 0.103 | 0.118 | 0.188 | 0.158 | 0.609 | 0.338 |
| head | 0.028 | 0.039 | 0.031 | 0.035 | 0.035 | 0.044 |

- **Batch size 1:** INT8 is slower than FP16 for *every* unit (+8% to +45%). Per-kernel launch and
  Q/DQ overhead dominate; there is no compute to save.
- **Batch sizes 8 and 32:** INT8 is faster for all eight residual blocks (down to 0.46× the FP16
  time for `layer4.1` at batch 32), but still **slower for the stem and the head**, at every batch size.

**What the search selected (using the lookup table):**

| Batch | Budget | Selected configuration | Note |
|---|---|---|---|
| 1 | all budgets | `0000000000` (all-FP16) | INT8 never faster, so the selector correctly keeps FP16 and spends only the 11 sensitivity evaluations (outline §14) |
| 8, 32 | 0.1 pp | greedy `0011111110`; optimum by the table `0111101111` | greedy is 0.6% (bs 8) / 3.7% (bs 32) slower than the table's optimum |
| 8, 32 | ≥ 0.2 pp | `0111111110` (stem and head stay FP16), identical to the table's optimum | 18 evaluations, vs 1,024 for exhaustive search |

So **the selected configuration depends on batch size** (none vs eight INT8 units), and on the budget
at the tightest setting. Greedy needs 18 evaluations (11 for the sensitivity scan plus 7), or only 11 at
batch size 1 where nothing is flipped. Random search given the same number of evaluations ends up
4.5% to 11.7% slower than the optimum on average, depending on batch size and budget (the `random`
rows of `results/t4/search_results.csv`). It needs about 200 evaluations to get within ~3% and still
has a 65% chance of missing the optimum at 200 (`random_curve.csv`, bs 32, 0.2 pp). Greedy at 0.2 pp
and above matches the table's optimum at every batch size. At 0.1 pp the pairwise-swap local search
does **not** help much: it leaves bs 8 unchanged (still 0.58% off, 22 evaluations) and moves bs 32
from 3.70% to 3.66% off (25 evaluations).

**Experiment 6: how good are the two latency models?** (`results/t4/verify.csv`,
`results/tables/latency_error.md`, `fig4_latency_model_t4.png`, `fig6_speedups_t4.png`).
Full TensorRT engines were built for the configurations the searches selected (12 / 17 / 16 at batch
1 / 8 / 32). The context-aware model is scored only on configurations it was **not** fitted to
(held-out: 10 / 13 / 12).

| Batch | Additive: mean abs. error (max) | Context-aware, held-out: mean abs. error (max) |
|---|---|---|
| 1 | 19.5% (48.6%) | 12.1% (30.0%) |
| 8 | 15.5% (39.1%) | **1.2% (2.2%)** |
| 32 | 31.2% (**107.7%**) | **2.4% (5.3%)** |

- **The additive table fails, as diagnosed in the first run.** A unit measured alone pays an
  INT8↔FP16 conversion at both ends; in a full engine consecutive INT8 units stay in INT8 and
  fuse, so the sum overestimates INT8 cost (all-INT8 at batch 32: table 6.05 ms, measured 2.91 ms).
- **The context-aware model fixes this at batch sizes 8 and 32** (error 15–31% → 1–2%) with 31
  parameters fitted to ~56 engine measurements per batch size.
- **Batch size 1 is not fixed** (12% held-out error). Latencies there are 0.6–1.0 ms, close to
  launch overhead and timer noise, so the model has little structure to learn; no explanation beyond
  this has been verified.

**Selection results, measured on full TensorRT engines (T4, validation drop ≤ budget):**

| Batch | Budget | Additive-table pick (real ms) | Context-aware greedy pick (real ms) | Real best among verified | all-FP16 / all-INT8 |
|---|---|---|---|---|---|
| 1 | 0.2 pp | all-FP16 (1.04) | `1011111110` (**0.59**, 1.75×) | same as context pick | 1.04 / 0.84 |
| 8 | 0.2 pp | `0111111110` (1.29, 1.83×) | `0111111111` (2.22, 1.06×) | `1111101011` (1.25, 1.89×) | 2.35 / 1.76 |
| 8 | ≥ 0.3 pp | `0111111110` (1.29, 1.83×) | all-INT8 (1.76, 1.33×) | additive pick | 2.35 / 1.76 |
| 32 | 0.2 pp | `0011111110` (4.53, 1.47×) | `0111111111` (4.18, 1.59×) | `1111101011` (3.90, 1.71×) | 6.66 / 2.91 |
| 32 | ≥ 0.3 pp | `0111111110` (4.09, 1.63×) | all-INT8 (2.91, **2.29×**) | context pick | 6.66 / 2.91 |

(At batch 1 and ≥ 0.3 pp the table's INT8 estimate is wrong the other way, so it keeps all-FP16.)

What this shows, honestly:
- **Batch size 1:** the additive table keeps FP16 (1.00×); the context-aware model finds a mixed
  configuration that is **1.75× faster** and beats all-INT8 (0.84 ms). A clear win.
- **Batch size 32, budgets ≥ 0.3 pp:** the context-aware selection (all-INT8) is 29% faster than
  the additive pick (2.91 vs 4.09 ms), as predicted in the first run.
- **Batch sizes 8 and 32, tight budgets (0.1–0.2 pp): the context-aware pick is not reliably
  better.** At batch 8, 0.2 pp, the model predicted 1.28 ms for `0111111111` but the engine took
  2.22 ms (FP16 stem followed by an all-INT8 body). This configuration is far from the ones the
  model was fitted on, so the 31-parameter model extrapolates badly there. The dynamic greedy is
  1.8% (bs 8) and 9.3% (bs 32) from the *model's* exhaustive optimum at 0.2 pp, and the static greedy
  is 23.7% / 36.2% away, so the search is sound with respect to its model; the model is the weak link
  for this corner. The model's own exhaustive optimum (`1111101011`) is the best verified
  configuration at both batch sizes (1.89× and 1.71×).
- **Random search** with the same evaluation budget lands 20–35% above the model's optimum on
  average (additive: 5–11%), so the sensitivity-guided search still clearly wins on search cost
  (17–20 evaluations vs 1,024).
- The follow-up suggested by this result, re-measuring the model's top candidates on real engines
  and keeping the fastest, **is now step 4 of PrecisionPilot** (§5.6.1). In these run-2 data the
  shortlist at batch 8 / 0.2 pp would contain `0011111110` (1.44 ms measured) instead of the
  2.22 ms pick. Run 3 measures it end to end.
- Timing variance between engines is real: TensorRT picks tactics per build, so two layouts that
  differ in one block can differ more than the model predicts (all-INT8 at batch 8: 1.76 ms;
  `1111111110`: 0.98 ms). Step 4 measures rather than trusts these numbers.

**Real INT8 accuracy vs the simulation** (`engine_accuracy.csv` vs `final_test.csv`, 5,000 test
images): the TensorRT engines and the fake-quant simulation agree to within about ±0.1 pp, so the
simulation is a faithful accuracy proxy for the real kernels. No verified configuration is more than
0.02 pp below FP32 on the test split (simulated); the selected ones are 0.02–0.16 pp *above* it,
which is within noise.

### 7.7 Memory: does mixing INT8 and FP16 save memory?
Source: `results/tables/memory.md`, `fig5_memory_t4.png`, `verify.csv` (TensorRT 10.16, T4).
`gpu_footprint_mb` is the measured drop in free GPU memory after loading the engine, creating its
execution context and I/O buffers and running one batch. It includes the CUDA/TensorRT context
overhead, so compare configurations with each other rather than reading it as pure model memory.

| Batch | Configuration | Weights (MB) | Engine (MB) | Activation scratch (MB) | GPU footprint (MB) |
|---|---|---|---|---|---|
| 1 | all-FP16 | 22.35 | 22.59 | 2.81 | 37.7 |
| 1 | `1011111110` (selected) | 11.26 (−50%) | 11.57 (−49%) | 4.44 (+58%) | 39.9 (+6%) |
| 1 | all-INT8 | 11.18 (−50%) | 11.54 (−49%) | 0.60 (−79%) | 33.6 (**−11%**) |
| 8 | all-FP16 | 22.35 | 22.65 | 19.27 | 54.5 |
| 8 | all-INT8 (= selected at ≥ 0.3 pp) | 11.18 (−50%) | 11.56 (−49%) | 4.82 (−75%) | 39.9 (**−27%**) |
| 32 | all-FP16 | 22.35 | 22.55 | 77.07 | 132.1 |
| 32 | all-INT8 (= selected at ≥ 0.3 pp) | 11.18 (−50%) | 11.50 (−49%) | 19.27 (−75%) | 75.5 (**−43%**) |

**Answer.** Yes, and the saving grows with batch size.
- **Weights / engine size: about 50% smaller** for any configuration that quantizes the residual
  blocks, because FP16 stores 2 bytes per weight and INT8 1 byte. The stem and head hold under 0.2%
  of the parameters, so leaving them in FP16 costs almost nothing here.
- **Runtime GPU footprint (measured): 27% smaller at batch 8 and 43% smaller at batch 32** with
  the context-aware selection (all-INT8 at budgets ≥ 0.3 pp); 11% smaller at batch 1. The saving is
  larger at big batches because activation memory scales with batch size and INT8 tensors are half
  the size (activation scratch −75%).
- **Caveat: mixing is not automatically a memory win.** At batch 1 the mixed pick `1011111110` uses
  58% *more* activation scratch than all-FP16 (and 6% more total footprint), because every
  FP16↔INT8 boundary needs reformat buffers. This explanation is an inference from the numbers, not
  separately verified. Memory and latency can therefore disagree: at batch 1 the mixed pick is the
  fastest configuration but not the smallest.

**Run 3 (`fig5_memory_t4.png`, 1 pp budget).** The numbers above are reproduced, now for
PrecisionPilot's final layouts:

| Batch | Layout | Weights (engine) | Activation scratch | GPU footprint |
|---|---|---|---|---|
| 1 | all-FP16 → PrecisionPilot `0011111110` | 22.6 → 11.7 MB (−48%) | 2.81 → 2.83 MB | 37.8 → 37.8 MB (±0%) |
| 8 | all-FP16 → PrecisionPilot `1111110111` | 22.7 → 12.8 MB (−44%) | 19.3 → 5.0 MB (−74%) | 54.5 → 39.9 MB (**−27%**) |
| 32 | all-FP16 → PrecisionPilot (all-INT8) | 22.6 → 11.5 MB (−49%) | 77.1 → 19.3 MB (−75%) | 132.1 → 75.5 MB (**−43%**) |

At batch 1 the mixed layout saves weights but not total memory. The FP16↔INT8 boundaries need
reformat buffers that cancel the saving. Memory and speed can disagree there: all-INT8 is the
smallest (−11%) but PrecisionPilot's layout is the fastest.

**Host RAM (normal memory).** The question was whether the computer's RAM also changes with
precision. Run 3 measured the increase in the process's resident memory (`host_ram_mb`) when
each of 213 engines was deserialized, given a context and run. The increase was **0 MB for 210
engines and at most 2.5 MB** for the other three, with no relation to the layout. The weights and
activations live in GPU memory, and the host process holds the CUDA/TensorRT runtime, whose size
does not depend on precision. **Precision changes GPU memory, not RAM**, so the report compares
GPU memory only.

The whole chain is checked end to end by `python -m precisionpilot pipeline --smoke`. That run
uses synthetic data, random weights and two mock GPU profiles; its numbers only show that the
code works and are not results.

### 7.8 Interactive demo (`src/precisionpilot/demo/`)
`python -m precisionpilot demo` starts a small FastAPI server with a single-page frontend
written in plain HTML, CSS and JavaScript, with no build step. The page tells the project as a
story, in the same order as this report, and every number on it is a real measurement or a real
evaluation.

| Endpoint | Purpose |
|---|---|
| `GET /api/story?gpu` | Everything the page needs in one request: units, the accuracy of all 1,024 layouts, the latency model per batch size, measured engines, sensitivity, PrecisionPilot's final picks, the headline table |
| `GET /api/replay?gpu&batch_size&budget` | PrecisionPilot's search for one setting as an ordered list of steps (scan, search, shortlist), plus the shortlist with predicted and measured times and the final choice |
| `GET /api/samples` | CIFAR-10 test images |
| `GET /api/predict?sample_id&config` | Top-3 class probabilities from FP32 and from the chosen layout |
| `POST /api/upload?config` | The same, for an uploaded image (centre-cropped and resized to 32×32) |

Page sections:
1. **Idea:** ten clickable blocks. Toggling one updates time per batch (latency model, or the
   measured time if that engine was built), accuracy, weight size and GPU memory instantly. The
   presets are all-FP16, all-INT8 and PrecisionPilot's pick.
2. **Search:** the four steps, and a replay you can play or step through. It shows each layout
   checked, why, and the evaluation counter against 1,024, ending in the timed shortlist with
   the fastest measured layout chosen.
3. **Batch size:** PrecisionPilot's layout and speed-up at batch 1, 8 and 32 side by side.
4. **Memory:** total GPU memory by batch size (line chart) and where it goes (stacked bars),
   with tooltips. A host-RAM sentence appears only when it was measured.
5. **Results:** the headline table (all-FP16, all-INT8, original method, PrecisionPilot), all
   measured.
6. **Try it:** classify a test image or your own upload with FP32 and with the current layout.

The batch-size and budget controls are shared across sections. A collapsible "How these numbers
were measured" section holds the details.

Design: one token system (a 4 px spacing scale, Inter + JetBrains Mono, a neutral palette with
one blue ramp shared with the figures, one radius and shadow scale), separately tuned light and
dark themes, and a responsive layout checked at 375 px and 1280 px. Precision is always written
("FP16"/"INT8") as well as coloured.

On Apple GPUs (MPS), which have no fused fake-quantization kernels, an equivalent hand-written
quantize step is used. A test checks that it matches the native kernel bit for bit.

## 8. Limitations

*(Collected throughout the project.)*
- Accuracy is measured with **simulated** INT8. The real TensorRT kernels can differ slightly,
  for example in rounding and fused-epilogue behaviour. TensorRT test accuracy of the chosen
  configurations is reported alongside the simulated numbers to quantify this.
- The original method estimates a configuration's latency **additively** from per-unit
  measurements. Real engines fuse across unit boundaries and pay reformat costs at precision
  changes. On the T4 the error reaches +107% (median |error| 15.6%) and measurably misleads the
  selection (§7.6). This motivated steps 2 and 4 of PrecisionPilot.
- The context-aware model is itself an approximation (a linear model with boundary terms); it cannot
  represent effects that depend on more than a unit's immediate neighbours. Its error is measured on
  configurations held out from fitting. Both models are compared on real hardware (§7.6, Experiment 6).
  Step 4 limits the damage of model errors, but only among the five candidates it times. A fast
  layout that the model ranks low is never timed. This happened once in run 3 (batch 8, 0.2 pp;
  §7.6.1).
- TensorRT chooses kernels (tactics) per engine build, so measured latency has build-to-build
  variance that no static model captures.
- Memory figures from TensorRT are for one engine at a static batch size; they exclude the CUDA
  context and PyTorch's own allocator state. Host RSS deltas are noisy (allocator reuse) and are
  only used to show that host RAM does not track precision.
- Up to run 2, search accuracies came from 1,000 images (one image = 0.1 pp, standard error about
  0.6 pp). From run 3 on they use 5,000 (0.02 pp per image, standard error about 0.27 pp).
  Differences of a tenth of a point are still within noise, which is why the scan ranks units
  by KL divergence rather than by accuracy drop.
- All timing results so far are from a single GPU model (Kaggle T4, shared infrastructure; the
  exact GPU instance can vary between sessions).
- On machines without CUDA (the Mac), latency comes only from the `mock` analytic backend.
  Those numbers check that the code works and are never reported as results.

## 9. Reproduction guide

See [README.md](README.md) for environment setup on macOS, Windows and Kaggle. Always run
`python -m precisionpilot env-check` first.

## 10. Testing

- Framework: `pytest`, CPU-only by default. Tests marked `gpu` / `trt` are skipped
  automatically when CUDA / TensorRT is unavailable.
- CI: GitHub Actions on Ubuntu, Windows and macOS (`.github/workflows/tests.yml`), also running
  `ruff` lint.

- Local runs are limited to **2 CPU threads** (`tests/conftest.py`, `utils.limit_threads`).

| Test file | Covers |
|---|---|
| `tests/test_config_utils.py` | config loading, overrides, unknown-key rejection, path resolution, seeding, device selection, JSON IO, `env-check` CLI |
| `tests/test_data.py` | split sizes, disjointness and coverage, determinism, stratification, persistence; batching; preprocessing (resize, normalisation, dtype); seeded augmentation |
| `tests/test_model_train.py` | 10-unit view equals torchvision forward and shares parameters; per-unit input shapes; accuracy function; FP16 copy; end-to-end smoke training + checkpoint reload + baselines |
| `tests/test_quant.py` | config encoding; fake-quant error ≤ scale/2, idempotence, grid and clipping; per-channel scales; minmax/percentile calibration; exact BN folding; mixed-model calibration, FP16/INT8 error ordering, config switching; ONNX Q/DQ placement and constant scales |
| `tests/test_sensitivity.py` | distinct-evaluation counting, sensitivity scan cost (N+1) and drops, scoring order, exclusion of units that are slower in INT8 |
| `tests/test_latency.py` | timing statistics, mock backend determinism and profiles, LUT build / estimate / save / load, verification error; `gpu`/`trt`-marked real-hardware tests (TensorRT engine build, engine cache, TRT vs simulated accuracy) |
| `tests/test_experiments.py` | prefix-tree exhaustive table equals direct per-config evaluation; search suite invariants (exhaustive gap 0, nothing beats the optimum, search-time accounting, random curve); chosen configs; summary table; end-to-end smoke pipeline (all result files + figures); CLI |
| `tests/test_quant.py` (export) | also: the exporter never moves the live GPU-resident modules to the CPU (regression test for a bug that would have broken the second batch size of the GPU run); the TensorRT INT8 flag is set exactly when the graph has Q/DQ nodes |
| `tests/test_context.py` | feature construction with virtual FP16 ends; fitting set is unique, structured and deterministic; the model recovers a synthetic boundary-cost world exactly; ridge prior keeps a data-starved fit sane; save/load round trip; on the mock backend the context model has far lower held-out error than the additive table; weight size is 2 / 1 bytes per parameter; memory and latency-model comparison tables; error summary reports only held-out configurations |
| `tests/test_demo.py` | page and static files; `/api/story` (all 1,024 accuracies, latency model per batch size, picks and headline, GPU switch); `/api/replay` (scan first, phases in order, total ≥ search evaluations < 1,024, pick and final in the shortlist); input validation (unknown GPU or batch size, out-of-range budget, malformed config); sample and uploaded-image prediction; unreadable upload; not-ready state |
| `tests/test_pilot.py` | PrecisionPilot: the KL `unit_cost` changes the flip order; the shortlist starts with the pick, is feasible, ordered by predicted latency, capped and skips supersets of infeasible layouts; bootstrap sensitivity table and rank stability; Spearman; per-tensor (naive) weight scales; host RSS helper |
| `tests/test_search.py` (dynamic greedy) | also: dynamic greedy finds runs of INT8 units that the static greedy cannot (pair look-ahead), extends a run to reach the optimum, and equals static greedy on additive problems |
| `tests/test_search.py` | 25 random synthetic problems with interacting units: greedy is always feasible, exhaustive equals brute force, local search never makes things worse; greedy optimal on additive problems; skip vs stop; fallbacks; random-search reproducibility and evaluation budget; neighbourhood; gap and Pareto front |

## 11. Project log

| Phase | Content | Status |
|---|---|---|
| 0 | Scaffold, packaging, config, CLI, env-check, CI, literature check | done |
| 1 | Data splits, model, FP32/FP16 baselines, Kaggle fine-tuning | done (training run pending on Kaggle) |
| 2 | Simulated INT8, calibration, sensitivity scan, ONNX Q/DQ export | done |
| 3 | Latency harness, backends, lookup table, TensorRT verification | done (TensorRT runs pending on GPU machines) |
| 4 | Greedy / random / exhaustive / local search | done |
| 5 | Experiments 1–6, Kaggle T4 benchmark | done (GPU runs pending) |
| 6 | Plots and summary tables | done |
| 7 | Web demo | done |
| 9 | Context-aware latency model, dynamic greedy, memory metrics (added after the first T4 run exposed the additive model's error) | T4 re-run done (§7.6, §7.7); RTX 3050 Ti run pending |
| 10 | PrecisionPilot rework: KL-ranked scan on 5,000 images with bootstrap CIs, measured shortlist (step 4), recipe ablation, host-RAM metric, six-figure report, story-style demo | done; T4 run 3 (§7.5.1, §7.6.1, §7.7); RTX 3050 Ti pending |
| 8 | Final documentation | after run 3 and the RTX 3050 Ti run |

## 12. References

1. B. Jacob et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR 2018.
2. R. Krishnamoorthi. *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper.* arXiv:1806.08342, 2018.
3. H. Wu, P. Judd, X. Zhang, M. Isaev, P. Micikevicius. *Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation.* arXiv:2004.09602, 2020.
4. B. Wu et al. *Mixed Precision Quantization of ConvNets via Differentiable Neural Architecture Search.* arXiv:1812.00090, 2018.
5. K. Wang, Z. Liu, Y. Lin, J. Lin, S. Han. *HAQ: Hardware-Aware Automated Quantization with Mixed Precision.* CVPR 2019.
6. Z. Dong, Z. Yao, A. Gholami, M. Mahoney, K. Keutzer. *HAWQ: Hessian AWare Quantization of Neural Networks with Mixed-Precision.* ICCV 2019.
7. Z. Dong et al. *HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks.* NeurIPS 2020.
8. Z. Yao et al. *HAWQ-V3: Dyadic Neural Network Quantization.* ICML 2021.
9. Y. Cai et al. *ZeroQ: A Novel Zero Shot Quantization Framework.* CVPR 2020.
10. Y. Li et al. *BRECQ: Pushing the Limit of Post-Training Quantization by Block Reconstruction.* ICLR 2021.
11. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
12. A. Krizhevsky. *Learning Multiple Layers of Features from Tiny Images.* Tech. report, 2009 (CIFAR-10).
13. NVIDIA. *TensorRT Developer Guide — Working with Quantized Types (explicit quantization, Q/DQ).*
