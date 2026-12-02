"""Regenerate the report figures and tables from the result CSVs (``precisionpilot report``).

Figures (``results/figures/``), one question each:

=====================  ==========================================================
fig1_sensitivity       which blocks does INT8 disturb?
fig2_search_cost_<g>   evaluations needed to get near the optimum
fig3_layouts_<g>       PrecisionPilot's layout per batch size
fig4_latency_model_<g> per-block timing vs whole engines; the context-aware fix
fig5_memory_<g>        run-time GPU memory: FP16 vs PrecisionPilot vs INT8
fig6_speedups_<g>      measured speed-up over FP16 per method
=====================  ==========================================================

Tables (``results/tables/``): headline, memory, latency_error, summary (all methods, all budgets,
both latency models), sensitivity, recipe_ablation, final_test. ``story.json`` collects the
headline numbers for the documentation and the demo.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from precisionpilot.analysis import plots
from precisionpilot.analysis.compare import (
    final_picks,
    headline_table,
    latency_error_summary,
    latency_error_table,
    load_gpu,
    memory_table,
    primary_model,
    select_model,
)
from precisionpilot.analysis.tables import summary_table, to_markdown
from precisionpilot.utils import ensure_dir, load_json, save_json


def _gpu_dirs(results: Path) -> list[Path]:
    return sorted(p.parent for p in results.glob("*/search_results.csv"))


def _write(df: pd.DataFrame, tabs: Path, name: str) -> None:
    df.to_csv(tabs / f"{name}.csv", index=False)
    (tabs / f"{name}.md").write_text(to_markdown(df))


def build_report(results: Path, main_budget: float, log=print,
                 extra_budgets: Sequence[float] = ()) -> list[Path]:
    results = Path(results)
    figs = ensure_dir(results / "figures")
    tabs = ensure_dir(results / "tables")
    for old in list(figs.glob("*.png")) + list(tabs.glob("*.md")) + list(tabs.glob("*.csv")):
        old.unlink()          # figures and tables are fully regenerated
    out: list[Path] = []
    acc_dir = results / "accuracy"
    story: dict = {"main_budget_pp": main_budget}

    sens_path = acc_dir / "sensitivity.csv"
    if sens_path.exists():
        sens = pd.read_csv(sens_path)
        stab_path = acc_dir / "sensitivity_stability.json"
        stab = load_json(stab_path) if stab_path.exists() else None
        out.append(plots.plot_sensitivity(sens, figs / "fig1_sensitivity.png", stab))
        cols = [c for c in ["unit", "name", "acc", "drop_vs_fp16", "drop_lo", "drop_hi", "kl",
                            "flip_pct"] if c in sens.columns]
        _write(sens[cols], tabs, "sensitivity")
        story["sensitivity"] = {"max_drop_pp": float(sens.drop_vs_fp16.abs().max()),
                                **(stab or {})}
    rec_path = acc_dir / "recipe_ablation.csv"
    if rec_path.exists():
        rec = pd.read_csv(rec_path, dtype={"config": str})
        _write(rec[["recipe", "label", "acc", "drop_vs_fp32", "kl", "flip_pct"]], tabs,
               "recipe_ablation")
        story["recipes"] = {r.recipe: float(r.drop_vs_fp32)
                            for r in rec[rec.label == "all-int8"].itertuples()}
    if (acc_dir / "reference.json").exists():
        story["reference"] = load_json(acc_dir / "reference.json")
    final_test = None
    if (acc_dir / "final_test.csv").exists():
        final_test = pd.read_csv(acc_dir / "final_test.csv", dtype={"config": str})
        _write(final_test, tabs, "final_test")

    budgets = sorted({main_budget, *extra_budgets})
    all_res, heads, mems, errs, picks_all = [], [], [], [], []
    for gdir in _gpu_dirs(results):
        g = load_gpu(gdir)
        gpu, res = g["gpu"], g["results"]
        all_res.append(res)
        model = primary_model(res)
        present = sorted(set(res.budget_pp.round(6)))
        bud = [b for b in budgets if round(b, 6) in present]
        main = main_budget if round(main_budget, 6) in present else present[-1]
        tight = min(bud) if bud else main

        picks = final_picks(g)
        head = headline_table(g, final_test)
        picks_all.append(picks)
        heads.append(head)
        if g["curve"] is not None:
            out.append(plots.plot_search_cost(select_model(res, model),
                                              select_model(g["curve"], model),
                                              figs / f"fig2_search_cost_{gpu}.png", tight))
        if head.measured_ms.notna().any():
            out.append(plots.plot_layouts(picks, head, figs / f"fig3_layouts_{gpu}.png", main))
            out.append(plots.plot_speedups(head, figs / f"fig6_speedups_{gpu}.png",
                                           sorted({tight, main})))
        err = latency_error_table(g)
        if len(err):
            errs.append(err)
            out.append(plots.plot_latency_model(err, figs / f"fig4_latency_model_{gpu}.png"))
        mem = memory_table(head, main)
        if len(mem) and mem.engine_mb.notna().any():
            mems.append(mem)
            out.append(plots.plot_memory(mem, figs / f"fig5_memory_{gpu}.png", gpu))
        story.setdefault("gpus", {})[gpu] = _gpu_story(head, picks, mem, main, tight)

    if all_res:
        _write(summary_table(pd.concat(all_res, ignore_index=True)), tabs, "summary")
    if heads:
        _write(pd.concat(heads, ignore_index=True), tabs, "headline")
        _write(pd.concat(picks_all, ignore_index=True), tabs, "final_picks")
    if mems:
        _write(pd.concat(mems, ignore_index=True), tabs, "memory")
    if errs:
        e = pd.concat(errs, ignore_index=True)
        _write(e, tabs, "latency_error")
        _write(latency_error_summary(e), tabs, "latency_error_summary")
    save_json(story, tabs / "story.json")
    for p in out:
        log(f"figure -> {p}")
    return out


def _gpu_story(head: pd.DataFrame, picks: pd.DataFrame, mem: pd.DataFrame, main: float,
               tight: float) -> dict:
    """Headline numbers of one GPU (for the documentation and the demo)."""
    def num(v):
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)

    s: dict = {"main_budget_pp": main, "tight_budget_pp": tight, "batch": {}}
    for bs in sorted(head.batch_size.unique()):
        d: dict = {}
        for b, key in ((main, "main"), (tight, "tight")):
            h = head[(head.batch_size == bs) & np.isclose(head.budget_pp, b)]
            p = h[h.method == "PrecisionPilot"]
            if not len(p):
                continue
            p = p.iloc[0]
            d[key] = {"config": p.config, "measured_ms": num(p.measured_ms),
                      "speedup": num(p.speedup_vs_fp16), "val_drop_pp": num(p.val_drop_pp),
                      "test_drop_pp": num(p.test_drop_pp), "n_evals": int(p.n_evals),
                      "gpu_footprint_mb": num(p.gpu_footprint_mb)}
        m = mem[mem.batch_size == bs] if len(mem) else mem
        if len(m):
            pm = m[m.method == "PrecisionPilot"]
            if len(pm):
                d["memory_saving_pct"] = num(pm.gpu_footprint_mb_saving_pct.iloc[0])
                d["weights_saving_pct"] = num(pm.engine_mb_saving_pct.iloc[0])
        s["batch"][str(int(bs))] = d
    return s
