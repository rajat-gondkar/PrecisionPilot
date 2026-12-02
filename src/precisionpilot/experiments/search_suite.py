"""Experiments 2-5: every search method x batch size x accuracy budget, for one GPU.

PrecisionPilot itself is the ``pilot`` method; the others are baselines and ablations.

Accuracy comes from the precomputed exhaustive table (hardware-independent, validation
subset). Latency comes from one of two models of that GPU, and every method runs under each:

* ``additive``: sum of per-unit lookup-table times (the original model),
* ``context``: context-aware model fitted to full-engine measurements (boundary costs).

Rows carry a ``latency_model`` column. Each method is still charged one
evaluation per distinct configuration it asks about; the estimated search time is
``n_evals x seconds-per-evaluation`` measured on the real model (``reference.json``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from precisionpilot.latency.lut import LatencyTable
from precisionpilot.precision import all_fp16, all_int8
from precisionpilot.search.common import Evaluator, TableAccuracy, make_result
from precisionpilot.search.exhaustive import exhaustive_search, gap_to_optimum
from precisionpilot.search.greedy import greedy_dynamic, greedy_search, shortlist
from precisionpilot.search.random_search import random_search

RANDOM_CURVE_EVALS = (5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500, 1024)


def _row(res, gpu, bs, budget, fp16_lat, opt_lat, sec_per_eval, seed=None, model="additive",
         size_fn=None) -> dict:
    size = size_fn(res.cfg) if size_fn else np.nan
    fp16_size = size_fn(all_fp16(len(res.config))) if size_fn else np.nan
    return {"gpu": gpu, "batch_size": bs, "budget_pp": budget, "latency_model": model,
            "method": res.method,
            "seed": seed, "config": res.config, "n_int8": res.config.count("1"),
            "model_mb": size, "size_saving_pct": 100.0 * (1 - size / fp16_size)
            if size_fn else np.nan,
            "val_acc": res.val_acc, "drop_pp": res.drop_pp, "est_latency_ms": res.latency,
            "speedup_vs_fp16": fp16_lat / res.latency if res.latency > 0 else np.nan,
            "gap_to_opt_pct": gap_to_optimum(res.latency, opt_lat),
            "n_evals": res.n_evals, "est_search_s": res.n_evals * sec_per_eval,
            "feasible": res.feasible}


def _run_cell(acc_table, reference_acc, lat, gpu, bs, budget, random_seeds, epsilon,
              sec_per_eval, n_units, log, model="additive", size_fn=None, unit_cost=None,
              shortlist_k: int = 5) -> tuple[list[dict], list[dict], list[dict]]:
    """All methods for one (batch size, budget) cell.

    Methods: the two baselines, ``pilot`` (PrecisionPilot: KL-ranked dynamic greedy, plus a
    shortlist for real-hardware timing), two ablations (``greedy-skip``: the outline's static
    greedy; ``greedy-dyn``: dynamic greedy ranked by top-1 drop instead of KL), random search
    with PrecisionPilot's evaluation count, and exhaustive search (the optimum under the model).
    """

    def new_ev() -> Evaluator:
        return Evaluator(acc_table, lat, reference_acc, budget)

    fp16_lat = lat(all_fp16(n_units))
    ex, _ = exhaustive_search(new_ev(), n_units)
    opt = ex.latency
    rows: list[dict] = []

    def add(res, seed=None, n_evals=None) -> None:
        r = _row(res, gpu, bs, budget, fp16_lat, opt, sec_per_eval, seed, model, size_fn)
        if n_evals is not None:
            r["n_evals"] = n_evals
            r["est_search_s"] = n_evals * sec_per_eval
        rows.append(r)

    add(make_result("all-fp16", new_ev(), all_fp16(n_units)))
    add(make_result("all-int8", new_ev(), all_int8(n_units)))
    ev = new_ev()
    pilot = greedy_dynamic(ev, n_units, epsilon, unit_cost=unit_cost, method="pilot")
    short = shortlist(ev, pilot.cfg, n_units, k=shortlist_k)
    total = ev.n_evals                       # search + shortlist accuracy checks
    add(pilot, n_evals=total)
    add(greedy_search(new_ev(), n_units, epsilon, "skip"))
    add(greedy_dynamic(new_ev(), n_units, epsilon))
    for seed in range(random_seeds):
        add(random_search(new_ev(), total, n_units, seed=seed), seed)
    add(ex)
    log(f"[{gpu}/{model}] bs={bs:<3} budget={budget:<4} pilot {pilot.config} "
        f"{pilot.latency:.3f} ms ({total} evals, gap {gap_to_optimum(pilot.latency, opt):+.1f}%)"
        f" | optimum {ex.config} {opt:.3f} ms")
    short_rows = [{"gpu": gpu, "batch_size": bs, "budget_pp": budget, "latency_model": model,
                   "rank": i, "config": c, "predicted_ms": p, "val_acc": a,
                   "drop_pp": reference_acc - a, "n_evals": n, "is_pick": i == 0}
                  for i, (c, p, a, n) in enumerate(short)]

    # Experiment 2: random-search quality as a function of its evaluation budget
    curve: list[dict] = []
    for n in RANDOM_CURVE_EVALS:
        gaps = [gap_to_optimum(random_search(new_ev(), n, n_units, seed=1000 + s).latency, opt)
                for s in range(random_seeds)]
        curve.append({"gpu": gpu, "batch_size": bs, "budget_pp": budget, "latency_model": model,
                      "n_evals": n,
                      "gap_mean_pct": float(np.mean(gaps)), "gap_std_pct": float(np.std(gaps)),
                      "gap_median_pct": float(np.median(gaps)),
                      "p_optimal": float(np.mean(np.isclose(gaps, 0.0)))})
    return rows, curve, short_rows


def run_search_suite(acc_table: TableAccuracy, reference_acc: float, lut: LatencyTable,
                     gpu: str, batch_sizes: Sequence[int], budgets: Sequence[float],
                     random_seeds: int = 20, epsilon: float = 0.01,
                     sec_per_eval: float = 0.0, n_units: int = 10,
                     log=print, supplementary: Sequence[float] = (), ctx_model=None,
                     unit_cost: dict[int, float] | None = None, shortlist_k: int = 5
                     ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """``supplementary`` budgets are tagged ``budget_kind="supplementary"`` (post-hoc additions);
    all others are ``"pre-registered"``. With ``ctx_model`` (a ContextLatencyTable), every cell is
    run twice: under the additive lookup table and under the context-aware model.
    ``unit_cost``: per-unit KL divergence from the sensitivity scan (PrecisionPilot's ranking).

    Returns (results, random_curve, shortlist)."""
    models = {"additive": lut}
    if ctx_model is not None:
        models["context"] = ctx_model
    size_fn = lut.model_mb if "params" in lut.df.columns else None
    rows, curve_rows, short_rows = [], [], []
    for model_name, model in models.items():
        for bs in batch_sizes:
            lat = model.latency_fn(bs)
            for budget in budgets:
                r, c, s = _run_cell(acc_table, reference_acc, lat, gpu, bs, budget,
                                    random_seeds, epsilon, sec_per_eval, n_units, log,
                                    model_name, size_fn, unit_cost, shortlist_k)
                kind = "supplementary" if budget in set(supplementary) else "pre-registered"
                for d in (*r, *c, *s):
                    d["budget_kind"] = kind
                rows += r
                curve_rows += c
                short_rows += s
    return pd.DataFrame(rows), pd.DataFrame(curve_rows), pd.DataFrame(short_rows)


def chosen_configs(results: pd.DataFrame, batch_size: int,
                   short: pd.DataFrame | None = None) -> list[tuple[str, str]]:
    """(config, label) pairs worth verifying on real hardware for one batch size.

    Covers every latency model in ``results`` (labels carry a ``[model]`` suffix when there is
    more than one) and every PrecisionPilot shortlist candidate. Duplicate configurations are
    measured once.
    """
    df = results[results["batch_size"] == batch_size]
    if "latency_model" not in df.columns:
        df = df.assign(latency_model="additive")
    models = list(dict.fromkeys(df["latency_model"]))
    out: list[tuple[str, str]] = []
    for method in ("all-fp16", "all-int8"):
        sub = df[df["method"] == method]
        if len(sub):
            out.append((sub["config"].iloc[0], method))
    for model in models:
        mdf = df[df["latency_model"] == model]
        tag = f"[{model}]" if len(models) > 1 else ""
        for budget, grp in mdf.groupby("budget_pp"):
            for method in ("pilot", "greedy-skip", "greedy-dyn", "exhaustive"):
                sub = grp[grp["method"] == method]
                if len(sub):
                    out.append((sub["config"].iloc[0], f"{method}@{budget:g}{tag}"))
            rnd = grp[grp["method"] == "random"].sort_values("est_latency_ms")
            if len(rnd):  # the median-latency random outcome is the typical one
                out.append((rnd["config"].iloc[len(rnd) // 2], f"random-median@{budget:g}{tag}"))
    if short is not None and len(short):
        s = short[short["batch_size"] == batch_size]
        if "context" in set(s["latency_model"]):   # time only the primary model's shortlist
            s = s[s["latency_model"] == "context"]
        for r in s.itertuples():
            out.append((r.config, f"shortlist{r.rank}@{r.budget_pp:g}[{r.latency_model}]"))
    seen, uniq = set(), []
    for c, label in out:
        if c not in seen:
            uniq.append((c, label))
            seen.add(c)
    return uniq
