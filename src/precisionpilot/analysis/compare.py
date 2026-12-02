"""Join search results with real full-engine measurements.

Everything the report and the demo show about *real* hardware goes through here:

* :func:`measurements`: every full-engine measurement of one GPU (context-model fitting set +
  verification set), one row per (batch size, configuration), with memory where recorded.
* :func:`final_picks`: PrecisionPilot's final answer per (batch size, budget): the fastest
  *measured* configuration of its shortlist (falls back to the search's pick for result files
  from before the shortlist existed).
* :func:`headline_table`: all-FP16 / all-INT8 / the outline's original method / PrecisionPilot,
  measured, per batch size and budget.
* :func:`memory_table`, :func:`latency_error_table`: memory and latency-model accuracy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from precisionpilot.precision import cfg_to_str

FP16_CFG = cfg_to_str((0,) * 10)
INT8_CFG = cfg_to_str((1,) * 10)
MEM_COLS = ("engine_mb", "activation_memory_mb", "gpu_footprint_mb", "host_ram_mb")

# the methods shown in the headline, in display order
HEADLINE = [("all-FP16", "all-fp16", None), ("all-INT8", "all-int8", None),
            ("Original method", "greedy-skip", "additive"), ("PrecisionPilot", "pilot", None)]


def primary_model(res: pd.DataFrame) -> str:
    """The latency model PrecisionPilot uses: ``context`` if present, else ``additive``."""
    if "latency_model" in res.columns and "context" in set(res["latency_model"]):
        return "context"
    return "additive"


def select_model(df: pd.DataFrame, model: str) -> pd.DataFrame:
    return df[df["latency_model"] == model] if "latency_model" in df.columns else df


def pilot_method(res: pd.DataFrame) -> str:
    """``pilot`` in current results; older result files only have the greedy variants."""
    methods = set(res["method"])
    for m in ("pilot", "greedy-dyn", "greedy-skip"):
        if m in methods:
            return m
    raise ValueError("no search method in results")


def load_gpu(gdir: Path) -> dict:
    """All result files of one GPU folder (missing optional files are None)."""
    def csv(name):
        p = gdir / name
        return pd.read_csv(p, dtype={"config": str}) if p.exists() else None

    res = csv("search_results.csv")
    if res is not None:
        if "latency_model" not in res.columns:
            res["latency_model"] = "additive"
        for col in ("model_mb", "size_saving_pct"):
            if col not in res.columns:
                res[col] = np.nan
        res["gpu"] = gdir.name
    out = {"gpu": gdir.name, "results": res, "curve": csv("random_curve.csv"),
           "verify": csv("verify.csv"), "train": csv("ctx_train.csv"),
           "shortlist": csv("shortlist.csv"), "lut": csv("lut.csv")}
    if out["curve"] is not None and "latency_model" not in out["curve"].columns:
        out["curve"]["latency_model"] = "additive"
    return out


def measurements(g: dict) -> pd.DataFrame:
    """One row per (batch_size, config) measured on the real engine; verification rows win."""
    frames = []
    if g.get("train") is not None:
        t = g["train"].rename(columns={"median_ms": "measured_ms"})
        t["source"] = "fit"
        frames.append(t)
    if g.get("verify") is not None:
        v = g["verify"].rename(columns={"measured_median_ms": "measured_ms"})
        v["source"] = "verify"
        frames.append(v)
    if not frames:
        return pd.DataFrame(columns=["batch_size", "config", "measured_ms", *MEM_COLS])
    keep = ["batch_size", "config", "measured_ms", "source", *MEM_COLS]
    df = pd.concat([f[[c for c in keep if c in f.columns]] for f in frames], ignore_index=True)
    for c in MEM_COLS:
        if c not in df.columns:
            df[c] = np.nan
    # prefer verification measurements, but keep memory recorded on the fitting set
    df = df.sort_values("source", key=lambda s: s.eq("verify"), ascending=False)
    agg = {"measured_ms": "first", "source": "first",
           **{c: (lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan)
              for c in MEM_COLS}}
    return df.groupby(["batch_size", "config"], as_index=False).agg(agg)


def _measured(meas: pd.DataFrame, bs: int, cfg: str) -> pd.Series | None:
    row = meas[(meas.batch_size == bs) & (meas.config == cfg)]
    return row.iloc[0] if len(row) else None


def final_picks(g: dict) -> pd.DataFrame:
    """PrecisionPilot's final configuration per (batch size, budget), chosen on real timings."""
    res = g["results"]
    model = primary_model(res)
    r = select_model(res, model)
    meas = measurements(g)
    method = pilot_method(r)
    rows = []
    short = g.get("shortlist")
    for (bs, b), grp in r[r.method == method].groupby(["batch_size", "budget_pp"]):
        pick = grp.iloc[0]
        cands = [(pick.config, pick.est_latency_ms, pick.drop_pp)]
        if short is not None and len(short):
            s = select_model(short, model)
            s = s[(s.batch_size == bs) & np.isclose(s.budget_pp, b)]
            cands = [(c.config, c.predicted_ms, c.drop_pp) for c in s.itertuples()] or cands
        timed = []
        for cfg, pred, drop in cands:
            m = _measured(meas, int(bs), cfg)
            timed.append((m["measured_ms"] if m is not None else np.nan, cfg, pred, drop))
        known = [t for t in timed if pd.notna(t[0])]
        ms, cfg, pred, drop = min(known) if known else timed[0]
        rows.append({"gpu": g["gpu"], "batch_size": int(bs), "budget_pp": float(b),
                     "latency_model": model, "config": cfg, "predicted_ms": pred,
                     "measured_ms": ms, "drop_pp": drop, "n_evals": int(pick.n_evals),
                     "search_pick": pick.config, "search_pick_ms": timed[0][0],
                     "n_candidates": len(cands), "n_timed": len(known),
                     "changed_by_timing": cfg != pick.config})
    return pd.DataFrame(rows)


def headline_table(g: dict, final_test: pd.DataFrame | None = None) -> pd.DataFrame:
    """Measured latency, speedup, memory and accuracy of the four headline methods."""
    res = g["results"]
    meas = measurements(g)
    picks = final_picks(g)
    model = primary_model(res)
    test = {}
    if final_test is not None:
        test = dict(zip(final_test["config"], final_test["test_drop_pp"]))
    rows = []
    for (bs, b), grp in res.groupby(["batch_size", "budget_pp"]):
        fp16 = _measured(meas, int(bs), FP16_CFG)
        base = float(fp16["measured_ms"]) if fp16 is not None else np.nan
        for label, method, want_model in HEADLINE:
            if method == "pilot":
                p = picks[(picks.batch_size == bs) & np.isclose(picks.budget_pp, b)]
                if not len(p):
                    continue
                cfg, drop, n_evals = p.config.iloc[0], p.drop_pp.iloc[0], p.n_evals.iloc[0]
            else:
                sub = grp[(grp.method == method)
                          & grp.latency_model.eq(want_model or model)]
                if not len(sub):
                    continue
                cfg, drop, n_evals = sub.config.iloc[0], sub.drop_pp.iloc[0], sub.n_evals.iloc[0]
            m = _measured(meas, int(bs), cfg)
            ms = float(m["measured_ms"]) if m is not None else np.nan
            row = {"gpu": g["gpu"], "batch_size": int(bs), "budget_pp": float(b),
                   "method": label, "config": cfg, "n_int8": cfg.count("1"),
                   "val_drop_pp": float(drop), "test_drop_pp": test.get(cfg, np.nan),
                   "feasible": bool(drop <= b + 1e-9), "n_evals": int(n_evals),
                   "measured_ms": ms, "speedup_vs_fp16": base / ms if ms else np.nan}
            for c in MEM_COLS:
                row[c] = float(m[c]) if m is not None and pd.notna(m[c]) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def memory_table(head: pd.DataFrame, budget: float) -> pd.DataFrame:
    """all-FP16 / PrecisionPilot / all-INT8 memory at ``budget``, with savings vs all-FP16."""
    h = head[np.isclose(head.budget_pp, budget)
             & head.method.isin(["all-FP16", "PrecisionPilot", "all-INT8"])].copy()
    for c in MEM_COLS:
        if c == "host_ram_mb":      # ~0 MB per engine: a percentage saving is meaningless
            continue
        base = h[h.method == "all-FP16"].set_index(["gpu", "batch_size"])[c]
        ref = h.set_index(["gpu", "batch_size"]).index.map(base.to_dict())
        h[f"{c}_saving_pct"] = 100.0 * (1 - h[c].to_numpy() / np.asarray(ref, dtype=float))
    order = {"all-FP16": 0, "PrecisionPilot": 1, "all-INT8": 2}
    return h.sort_values(["gpu", "batch_size", "method"],
                         key=lambda s: s.map(order) if s.name == "method" else s)


def latency_error_table(g: dict) -> pd.DataFrame:
    """Per configuration: measured vs additive and context-aware predictions (held-out flag)."""
    v = g.get("verify")
    if v is None:
        return pd.DataFrame()
    out = v[["batch_size", "config", "measured_median_ms", "estimated_ms"]].rename(
        columns={"measured_median_ms": "measured_ms", "estimated_ms": "additive_ms"})
    if "ctx_estimated_ms" in v.columns:
        out["context_ms"] = v["ctx_estimated_ms"]
        out["context_heldout"] = ~v["ctx_trained"].astype(bool)
    out["gpu"] = g["gpu"]
    return out.drop_duplicates(["batch_size", "config"])


def latency_error_summary(err: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (gpu, bs), e in err.groupby(["gpu", "batch_size"]):
        a = 100 * (e.additive_ms - e.measured_ms).abs() / e.measured_ms
        row = {"gpu": gpu, "batch_size": int(bs), "n": len(e),
               "additive_mean_abs_pct": a.mean(), "additive_max_abs_pct": a.max()}
        if "context_ms" in e.columns:
            h = e[e.context_heldout]
            c = 100 * (h.context_ms - h.measured_ms).abs() / h.measured_ms
            row.update({"context_n_heldout": len(h), "context_mean_abs_pct": c.mean(),
                        "context_max_abs_pct": c.max()})
        rows.append(row)
    return pd.DataFrame(rows)
