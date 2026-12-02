"""Hardware-independent accuracy experiments.

* :func:`reference_accuracies` — FP32 / all-FP16 / all-INT8 baselines + cost of one evaluation
* :func:`exhaustive_accuracy_table` — all 1,024 configs (prefix-tree evaluation)
* :func:`run_sensitivity` — Experiment 1 (accuracy drop, KL divergence, bootstrap stability)
* :func:`run_recipe_ablation` — careful vs naive INT8 recipe
* :func:`final_test` — held-out test accuracy of selected configurations
"""

from __future__ import annotations

import time
from collections.abc import Iterable

import numpy as np
import pandas as pd
import torch

from precisionpilot.data import iterate_batches, preprocess
from precisionpilot.evaluate import accuracy
from precisionpilot.precision import (
    MixedPrecisionModel,
    all_configs,
    all_fp16,
    all_int8,
    cfg_to_str,
    one_hot,
    str_to_cfg,
)
from precisionpilot.utils import load_json, save_json


@torch.inference_mode()
def fp32_accuracy(mm: MixedPrecisionModel, x, y, device, batch_size, image_size) -> float:
    correct = 0
    for xb, yb in iterate_batches(x, y, batch_size):
        logits = mm.fp32_forward(preprocess(xb, device, image_size))
        correct += int((logits.argmax(1).cpu() == yb).sum())
    return 100.0 * correct / max(1, len(y))


def reference_accuracies(ws, log=print) -> dict:
    mm, dev, bs, sz = ws.mm, ws.device, ws.batch_size, ws.image_size
    out: dict = {}
    for split in ("val_subset", "val", "test"):
        x, y = ws.data.get(split)
        out[f"fp32_{split}"] = fp32_accuracy(mm, x, y, dev, bs, sz)
        for name, cfg in (("fp16", all_fp16()), ("int8", all_int8())):
            out[f"{name}_{split}"] = accuracy(mm.set_config(cfg), x, y, dev, bs, sz,
                                              torch.float16)
        out[f"n_{split}"] = int(len(y))
        log(f"{split:>10}: FP32 {out[f'fp32_{split}']:.2f}  FP16 {out[f'fp16_{split}']:.2f}  "
            f"INT8 {out[f'int8_{split}']:.2f}  (n={len(y)})")
    # cost of one accuracy evaluation on the search subset (used to report search time)
    x, y = ws.data.get("val_subset")
    t0 = time.perf_counter()
    reps = 3
    for cfg in [(1, 0) * 5, (0, 1) * 5, all_int8()][:reps]:
        accuracy(mm.set_config(cfg), x, y, dev, bs, sz, torch.float16)
    out["sec_per_eval"] = (time.perf_counter() - t0) / reps
    out["device"] = str(dev)
    out["budget_reference"] = "fp32_val_subset"
    save_json(out, ws.accuracy_dir / "reference.json")
    return out


def load_reference(ws) -> dict:
    return load_json(ws.accuracy_dir / "reference.json")


@torch.inference_mode()
def exhaustive_accuracy_table(mm: MixedPrecisionModel, x: np.ndarray, y: np.ndarray, device,
                              batch_size: int = 128, image_size: int = 224,
                              log=print) -> pd.DataFrame:
    """Accuracy of all 2^N configurations via depth-first traversal of the prefix tree.

    Configurations sharing their first k unit precisions share those k activations, so each
    batch needs 2 + 4 + ... + 2^N unit forwards instead of N * 2^N. Uses the same
    :meth:`MixedPrecisionModel.run_unit` as the normal forward -> identical predictions.
    """
    n = mm.n_units
    correct = np.zeros(2 ** n, dtype=np.int64)
    t0 = time.perf_counter()
    n_batches = int(np.ceil(len(y) / batch_size))

    def dfs(level: int, h: torch.Tensor, code: int, labels: torch.Tensor) -> None:
        if level == n:
            correct[code] += int((h.argmax(1) == labels).sum())
            return
        for b in (0, 1):
            dfs(level + 1, mm.run_unit(level, b, h), (code << 1) | b, labels)

    for bi, (xb, yb) in enumerate(iterate_batches(x, y, batch_size)):
        h0 = preprocess(xb, device, image_size, dtype=torch.float16)
        dfs(0, h0, 0, yb.to(device))
        log(f"exhaustive table: batch {bi + 1}/{n_batches} "
            f"({time.perf_counter() - t0:.0f}s)")
    cfgs = all_configs(n)  # itertools order == binary counting order == `code`
    return pd.DataFrame({"config": [cfg_to_str(c) for c in cfgs],
                         "n_int8": [sum(c) for c in cfgs],
                         "val_acc": 100.0 * correct / len(y)})


def build_accuracy_table(ws, log=print) -> pd.DataFrame:
    x, y = ws.data.get("val_subset")
    t0 = time.perf_counter()
    df = exhaustive_accuracy_table(ws.mm, x, y, ws.device, ws.batch_size, ws.image_size, log)
    df.attrs["seconds"] = time.perf_counter() - t0
    path = ws.accuracy_dir / "accuracy_table.csv"
    df.to_csv(path, index=False)
    log(f"saved {path} ({df.attrs['seconds']:.0f}s)")
    return df


@torch.inference_mode()
def per_image_stats(mm: MixedPrecisionModel, x: np.ndarray, y: np.ndarray, configs, device,
                    batch_size: int = 128, image_size: int = 224) -> dict:
    """Per-image correctness and output change for each configuration.

    Returns ``{"fp32_correct": bool[n], "fp32_pred": int[n], cfg: {"correct", "kl", "flip"}}``
    where ``kl`` is KL(FP32 softmax || config softmax) per image (in nats) and ``flip`` marks
    images whose predicted class differs from FP32's. KL is continuous, so it separates units
    whose top-1 accuracy changes by the same one or two images.
    """
    import torch.nn.functional as F

    out: dict = {c: {"correct": [], "kl": [], "flip": []} for c in configs}
    fp32_correct, fp32_pred = [], []
    for xb, yb in iterate_batches(x, y, batch_size):
        h = preprocess(xb, device, image_size)
        ref_logp = F.log_softmax(mm.fp32_forward(h).float(), dim=1)
        ref_pred = ref_logp.argmax(1)
        fp32_pred.append(ref_pred.cpu())
        fp32_correct.append(ref_pred.cpu() == yb)
        for c in configs:
            logp = F.log_softmax(mm.set_config(c)(h.half()).float(), dim=1)
            pred = logp.argmax(1)
            kl = (ref_logp.exp() * (ref_logp - logp)).sum(1)
            out[c]["correct"].append(pred.cpu() == yb)
            out[c]["kl"].append(kl.clamp(min=0).cpu())
            out[c]["flip"].append((pred != ref_pred).cpu())
    res = {k: {m: torch.cat(v).numpy() for m, v in d.items()} for k, d in out.items()}
    res["fp32_correct"] = torch.cat(fp32_correct).numpy()
    res["fp32_pred"] = torch.cat(fp32_pred).numpy()
    return res


def _rank(v: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = _rank(a), _rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def sensitivity_table(stats: dict, names, n_units: int, n_boot: int = 200,
                      seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Experiment 1 table from :func:`per_image_stats`, with bootstrap intervals.

    ``stability`` reports how reproducible each *ranking* of the units is: the mean Spearman
    correlation between the ranking on the full split and on bootstrap resamples of the images.
    """
    base = stats[all_fp16(n_units)]
    n = len(base["correct"])
    fp32_acc = 100.0 * stats["fp32_correct"].mean()
    fp16_acc = 100.0 * base["correct"].mean()
    units = [one_hot(i, n_units) for i in range(n_units)]
    corr = np.stack([stats[c]["correct"] for c in units]).astype(float)   # [U, n]
    kl = np.stack([stats[c]["kl"] for c in units]).astype(float)
    flip = np.stack([stats[c]["flip"] for c in units]).astype(float)
    drop = 100.0 * (base["correct"].astype(float)[None] - corr)           # per image, in pp
    rng = np.random.default_rng(seed)
    boot_drop, boot_kl = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boot_drop.append(drop[:, idx].mean(1))
        boot_kl.append(kl[:, idx].mean(1))
    boot_drop, boot_kl = np.array(boot_drop), np.array(boot_kl)
    full_drop, full_kl = drop.mean(1), kl.mean(1)
    rows = []
    for i, c in enumerate(units):
        acc = 100.0 * corr[i].mean()
        rows.append({"unit": i, "name": names[i], "config": cfg_to_str(c), "acc": acc,
                     "drop_vs_fp16": fp16_acc - acc, "drop_vs_ref": fp32_acc - acc,
                     "drop_lo": float(np.percentile(boot_drop[:, i], 2.5)),
                     "drop_hi": float(np.percentile(boot_drop[:, i], 97.5)),
                     "kl": float(full_kl[i]),
                     "kl_lo": float(np.percentile(boot_kl[:, i], 2.5)),
                     "kl_hi": float(np.percentile(boot_kl[:, i], 97.5)),
                     "flip_pct": 100.0 * float(flip[i].mean()),
                     "n_images": n})
    df = pd.DataFrame(rows)
    df["fp32_acc"] = fp32_acc
    df["fp16_acc"] = fp16_acc
    stability = {
        "n_images": n, "n_boot": n_boot,
        "rank_stability_accuracy_drop": float(np.nanmean(
            [_spearman(full_drop, b) for b in boot_drop])),
        "rank_stability_kl": float(np.nanmean([_spearman(full_kl, b) for b in boot_kl])),
        "pp_per_image": 100.0 / n,
    }
    return df, stability


def run_sensitivity(ws, split: str = "val", log=print, n_boot: int = 200,
                    tag: str = "") -> pd.DataFrame:
    """Experiment 1: per-unit sensitivity on the full validation split.

    For each unit alone in INT8: top-1 accuracy drop (with a bootstrap 95% interval), mean KL
    divergence of the output distribution from FP32 (the signal the search ranks by) and the
    share of images whose predicted class changes.
    """
    x, y = ws.data.get(split)
    n = ws.mm.n_units
    cfgs = [all_fp16(n)] + [one_hot(i, n) for i in range(n)]
    stats = per_image_stats(ws.mm, x, y, cfgs, ws.device, ws.batch_size, ws.image_size)
    df, stability = sensitivity_table(stats, ws.mm.names, n, n_boot, ws.cfg.seed)
    df["split"] = split
    path = ws.accuracy_dir / f"sensitivity{tag}.csv"
    df.to_csv(path, index=False)
    save_json(stability, ws.accuracy_dir / f"sensitivity_stability{tag}.json")
    for r in df.itertuples():
        log(f"unit {r.unit} {r.name:<9} INT8 -> drop {r.drop_vs_fp16:+.2f} pp "
            f"[{r.drop_lo:+.2f}, {r.drop_hi:+.2f}]  KL {r.kl:.2e}  flips {r.flip_pct:.2f}%")
    log(f"ranking stability (Spearman vs bootstrap): accuracy drop "
        f"{stability['rank_stability_accuracy_drop']:.2f}, KL {stability['rank_stability_kl']:.2f}")
    log(f"saved {path}")
    return df


RECIPES = {
    "careful": {"weight_granularity": "channel", "act_method": "percentile"},
    "naive": {"weight_granularity": "tensor", "act_method": "minmax"},
}


def run_recipe_ablation(ws, log=print) -> pd.DataFrame:
    """INT8 accuracy under the careful recipe (used everywhere) and a naive one.

    Naive = one weight scale per layer (instead of per output channel) and min/max activation
    ranges (instead of the 99.99th percentile): the simplest post-training recipe. Tests whether
    the model's robustness to INT8 is a property of the model or of the careful recipe.
    """
    import copy as _copy

    from precisionpilot.precision import build_mixed_model

    x, y = ws.data.get("val")
    n = ws.mm.n_units
    cfgs = [all_fp16(n), all_int8(n)] + [one_hot(i, n) for i in range(n)]
    rows = []
    calib_x, _ = ws.data.get("calib")
    for recipe, opts in RECIPES.items():
        cfg = _copy.deepcopy(ws.cfg)
        for k, v in opts.items():
            setattr(cfg.quant, k, v)
        mm = build_mixed_model(_copy.deepcopy(ws.model).cpu(), cfg, calib_x, ws.device)
        st = per_image_stats(mm, x, y, cfgs, ws.device, ws.batch_size, ws.image_size)
        fp32 = 100.0 * st["fp32_correct"].mean()
        for c in cfgs:
            label = ("all-fp16" if sum(c) == 0 else "all-int8" if sum(c) == n
                     else ws.mm.names[c.index(1)])
            acc = 100.0 * st[c]["correct"].mean()
            rows.append({"recipe": recipe, "config": cfg_to_str(c), "label": label,
                         "acc": acc, "drop_vs_fp32": fp32 - acc,
                         "kl": float(st[c]["kl"].mean()),
                         "flip_pct": 100.0 * float(st[c]["flip"].mean()), **opts})
        r = [x for x in rows if x["recipe"] == recipe and x["label"] == "all-int8"][0]
        log(f"recipe {recipe:<8} all-INT8 drop {r['drop_vs_fp32']:+.2f} pp, KL {r['kl']:.2e}")
        del mm
    df = pd.DataFrame(rows)
    path = ws.accuracy_dir / "recipe_ablation.csv"
    df.to_csv(path, index=False)
    log(f"saved {path}")
    return df


def final_test(ws, configs: Iterable[str], labels: Iterable[str] | None = None,
               log=print) -> pd.DataFrame:
    """Held-out test accuracy (simulated INT8) of selected configurations."""
    x, y = ws.data.get("test")
    ref = fp32_accuracy(ws.mm, x, y, ws.device, ws.batch_size, ws.image_size)
    configs = list(dict.fromkeys(configs))
    labels = list(labels) if labels is not None else [""] * len(configs)
    rows = []
    for c, label in zip(configs, labels):
        acc = accuracy(ws.mm.set_config(str_to_cfg(c)), x, y, ws.device, ws.batch_size,
                       ws.image_size, torch.float16)
        rows.append({"config": c, "label": label, "test_acc": acc, "fp32_test_acc": ref,
                     "test_drop_pp": ref - acc})
        log(f"test {c} {label:<20} {acc:.2f}% (drop {ref - acc:+.2f} pp)")
    df = pd.DataFrame(rows)
    path = ws.accuracy_dir / "final_test.csv"
    if path.exists():  # merge with earlier runs (e.g. other GPUs' chosen configs)
        old = pd.read_csv(path, dtype={"config": str})
        df = pd.concat([old[~old["config"].isin(df["config"])], df], ignore_index=True)
    df.to_csv(path, index=False)
    return df
