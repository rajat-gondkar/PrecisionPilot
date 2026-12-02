"""The six report figures. Each one answers one question; its title states the answer.

1. sensitivity   - which blocks does INT8 disturb? (accuracy drop with 95% CI, KL divergence)
2. search_cost   - how many evaluations does each search need to get close to the optimum?
3. layouts       - which blocks PrecisionPilot puts in INT8, per batch size
4. latency_model - can per-block timings predict a whole engine's latency? (no; context-aware: yes)
5. memory        - how much GPU memory does INT8 save at run time?
6. speedups      - measured speed-up over FP16 of each method

Every function takes data frames and an output path, and returns the path.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from precisionpilot.analysis.style import (
    COLORS,
    GRID,
    NEUTRAL,
    SEQ_DARK,
    SEQ_LIGHT,
    SURFACE,
    TEXT,
    TEXT_2,
    apply_style,
)
from precisionpilot.model import UNIT_NAMES


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _title(fig, title: str, subtitle: str = "") -> tuple[float, float, float, float]:
    """Figure title (the answer) and subtitle (how to read it), in a fixed-height header.

    Returns the ``rect`` to pass to ``tight_layout`` so the axes start below the header."""
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.12 / h, title, ha="left", va="top", fontsize=13, fontweight="bold",
             color=TEXT)
    if subtitle:
        fig.text(0.01, 1 - 0.42 / h, subtitle, ha="left", va="top", fontsize=9.5,
                 color=TEXT_2)
    return (0, 0, 1, 1 - (0.78 if subtitle else 0.5) / h)


# 1 ------------------------------------------------------------------ sensitivity
def plot_sensitivity(sens: pd.DataFrame, path: Path, stability: dict | None = None) -> Path:
    apply_style()
    has_kl = "kl" in sens.columns
    fig, axes = plt.subplots(1, 2 if has_kl else 1, figsize=(11 if has_kl else 6.5, 3.8),
                             squeeze=False)
    x = np.arange(len(sens))
    names = sens["name"].tolist()
    ax = axes[0, 0]
    drop = sens["drop_vs_fp16"].to_numpy()
    if "drop_lo" in sens.columns:
        err = np.vstack([drop - sens["drop_lo"], sens["drop_hi"] - drop])
        ax.errorbar(x, drop, yerr=err, fmt="o", color=COLORS["pilot"], ms=6, capsize=3,
                    elinewidth=1.2)
    else:
        ax.plot(x, drop, "o", color=COLORS["pilot"], ms=6)
    n = int(sens["n_images"].iloc[0]) if "n_images" in sens.columns else None
    if n:
        one = 100.0 / n
        ax.axhspan(-one, one, color=GRID, alpha=0.7, lw=0)
        ax.annotate(f"±1 image ({one:.2f} pp)", (-0.4, -one), xytext=(0, -3),
                    textcoords="offset points", ha="left", va="top", fontsize=8,
                    color=TEXT_2)
    ax.axhline(0, color=TEXT_2, lw=0.8)
    ax.set_xticks(x, names, rotation=35, ha="right")
    ax.set_ylabel("Top-1 drop vs FP16 (pp)")
    ax.set_title("Accuracy drop, 95% interval")
    ax.grid(axis="x", visible=False)
    if has_kl:
        ax = axes[0, 1]
        kl = sens["kl"].to_numpy()
        ax.bar(x, kl, width=0.62, color=COLORS["pilot"], edgecolor=SURFACE, lw=2)
        if "kl_lo" in sens.columns:
            ax.errorbar(x, kl, yerr=np.vstack([kl - sens["kl_lo"], sens["kl_hi"] - kl]),
                        fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
        ax.set_yscale("log")
        ax.set_xticks(x, names, rotation=35, ha="right")
        ax.set_ylabel("Output change, KL from FP32 (log)")
        ax.set_title("Output change: what PrecisionPilot ranks by")
        ax.grid(axis="x", visible=False)
    sub = "One block in INT8, the rest FP16."
    if stability:
        sub += (f" Ranking reproducibility (bootstrap Spearman): accuracy drop "
                f"{stability['rank_stability_accuracy_drop']:.2f}, KL "
                f"{stability['rank_stability_kl']:.2f}.")
    worst = float(np.nanmax(np.abs(drop)))
    rect = _title(fig, "INT8 barely disturbs any block: every single-block drop is within "
                       f"{worst:.2f} pp", sub)
    fig.tight_layout(rect=rect)
    return _save(fig, path)


# 2 ------------------------------------------------------------------ search cost
def plot_search_cost(res: pd.DataFrame, curve: pd.DataFrame, path: Path,
                     budget: float) -> Path:
    apply_style()
    bss = sorted(res.batch_size.unique())
    fig, axes = plt.subplots(1, len(bss), figsize=(3.9 * len(bss), 3.6), sharey=False,
                             squeeze=False)
    for ax, bs in zip(axes[0], bss):
        r = res[(res.batch_size == bs) & np.isclose(res.budget_pp, budget)]
        c = curve[(curve.batch_size == bs) & np.isclose(curve.budget_pp, budget)]
        c = c.sort_values("n_evals")
        ax.plot(c.n_evals, c.gap_mean_pct, color=COLORS["random"], lw=2, label="Random search")
        ax.fill_between(c.n_evals, np.maximum(c.gap_mean_pct - c.gap_std_pct, 0),
                        c.gap_mean_pct + c.gap_std_pct, color=COLORS["random"], alpha=0.15,
                        lw=0)
        for method, label, marker in (("pilot", "PrecisionPilot", "o"),
                                      ("greedy-skip", "Original greedy", "s")):
            p = r[r.method == method]
            if len(p):
                ax.plot(p.n_evals, p.gap_to_opt_pct, marker, ms=9, color=COLORS[method],
                        mec=SURFACE, mew=1.5, label=label, zorder=5)
        ax.plot([1024], [0], "*", ms=13, color=COLORS["exhaustive"], mec=SURFACE,
                label="Exhaustive (1,024)", zorder=5)
        ax.set_xscale("log")
        ax.set_xlabel("Accuracy evaluations (log)")
        ax.set_title(f"Batch {bs}")
        ax.set_ylim(bottom=-1)
    axes[0, 0].set_ylabel("Slower than the optimum (%)")
    axes[0, -1].legend(loc="upper right", fontsize=8)
    rect = _title(fig, _search_cost_title(res, curve, budget),
           f"Budget {budget:g} pp; latency from the context-aware model; random: mean ± std "
           "over 20 seeds.")
    fig.tight_layout(rect=rect)
    return _save(fig, path)


def _search_cost_title(res: pd.DataFrame, curve: pd.DataFrame, budget: float) -> str:
    """Headline from the data: PrecisionPilot's cost and gap vs what random search needs."""
    p = res[(res.method == "pilot") & np.isclose(res.budget_pp, budget)]
    if not len(p):
        return "Accuracy evaluations needed to get near the optimum"
    lo, hi = int(p.n_evals.min()), int(p.n_evals.max())
    evals = f"{lo}" if lo == hi else f"{lo}–{hi}"
    gap = float(p.gap_to_opt_pct.max())
    where = "reaches the optimum" if gap < 0.5 else f"gets within {gap:.0f}% of the optimum"
    rnd = res[(res.method == "random") & np.isclose(res.budget_pp, budget)]
    tail = ""
    if len(rnd):
        g = rnd.groupby("batch_size").gap_to_opt_pct.mean()
        tail = (f"; random search with as many lands {g.min():.0f}–{g.max():.0f}% slower "
                "on average")
    return f"PrecisionPilot {where} with {evals} evaluations{tail}"


# 3 ------------------------------------------------------------------ layouts
def plot_layouts(picks: pd.DataFrame, head: pd.DataFrame, path: Path, budget: float,
                 names=UNIT_NAMES) -> Path:
    apply_style()
    p = picks[np.isclose(picks.budget_pp, budget)].sort_values("batch_size")
    fig, ax = plt.subplots(figsize=(10, 0.75 * len(p) + 1.4))
    for i, r in enumerate(p.itertuples()):
        for j, b in enumerate(r.config):
            ax.add_patch(plt.Rectangle((j + 0.04, i + 0.08), 0.92, 0.84,
                                       color=SEQ_DARK if b == "1" else SEQ_LIGHT, lw=0))
            ax.text(j + 0.5, i + 0.5, "INT8" if b == "1" else "FP16", ha="center",
                    va="center", fontsize=8, color=SURFACE if b == "1" else TEXT)
        h = head[(head.batch_size == r.batch_size) & np.isclose(head.budget_pp, budget)
                 & (head.method == "PrecisionPilot")]
        sp = h.speedup_vs_fp16.iloc[0] if len(h) else np.nan
        note = (f"{r.measured_ms:.2f} ms · {sp:.2f}× vs FP16" if pd.notna(sp)
                else f"{r.measured_ms:.2f} ms")
        ax.text(len(r.config) + 0.2, i + 0.5, note, va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, len(names) + 3.2)
    ax.set_ylim(len(p), 0)
    ax.set_xticks(np.arange(len(names)) + 0.5, names, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(p)) + 0.5, [f"batch {b}" for b in p.batch_size])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    same = p.config.nunique() == 1
    rect = _title(fig, "The best layout depends on batch size" if not same
                  else "PrecisionPilot's layout", f"PrecisionPilot's final choice at a {budget:g} pp "
           "budget, timed on the real TensorRT engine.")
    fig.tight_layout(rect=rect)
    return _save(fig, path)


# 4 ------------------------------------------------------------------ latency model
def plot_latency_model(err: pd.DataFrame, path: Path) -> Path:
    apply_style()
    has_ctx = "context_ms" in err.columns
    fig, axes = plt.subplots(1, 2 if has_ctx else 1, figsize=(10 if has_ctx else 5, 4.2),
                             squeeze=False)
    bss = sorted(err.batch_size.unique())
    marks = dict(zip(bss, ["o", "s", "^", "D"]))
    panels = [("additive_ms", err, "Sum of per-block timings")]
    if has_ctx:
        panels.append(("context_ms", err[err.context_heldout],
                       "Context-aware model (held-out layouts)"))
    lo = err[["measured_ms", "additive_ms"]].min().min() * 0.8
    hi = err[["measured_ms", "additive_ms"]].max().max() * 1.2
    for ax, (col, df, title) in zip(axes[0], panels):
        ax.plot([lo, hi], [lo, hi], color=TEXT_2, lw=1, ls="--")
        for bs in bss:
            d = df[df.batch_size == bs]
            ax.plot(d.measured_ms, d[col], marks[bs], ms=6, color=COLORS["pilot"]
                    if col == "context_ms" else COLORS["greedy-skip"], alpha=0.8,
                    mec=SURFACE, label=f"batch {bs}")
        e = 100 * (df[col] - df.measured_ms).abs() / df.measured_ms
        ax.set_title(f"{title}: mean error {e.mean():.0f}%")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ticks = [v for v in (0.25, 0.5, 1, 2, 5, 10, 20, 50) if lo <= v <= hi]
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(FixedLocator(ticks))
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Measured on the GPU (ms)")
        ax.set_ylabel("Predicted (ms)")
        ax.legend(loc="upper left", fontsize=8)
    rect = _title(fig, "Timing blocks one by one misjudges whole engines; modelling the "
                       "INT8/FP16 boundaries fixes most of it",
           "Each point is one full TensorRT engine; on the dashed line the prediction is exact.")
    fig.tight_layout(rect=rect)
    return _save(fig, path)


# 5 ------------------------------------------------------------------ memory
MEM_COLORS = {"all-FP16": NEUTRAL, "PrecisionPilot": COLORS["pilot"],
              "all-INT8": COLORS["exhaustive"]}
_MEM_LINE = {"all-FP16": ("-", 2.0, 7), "all-INT8": ("-", 4.5, 10),
             "PrecisionPilot": ("--", 2.0, 6)}   # pilot drawn last, dashed: visible on overlap


def plot_memory(mem: pd.DataFrame, path: Path, gpu: str) -> Path:
    """(a) total GPU memory vs batch size; (b) where it goes at the largest batch size."""
    apply_style()
    m = mem[mem.gpu == gpu]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    labelled = set()
    for name in ("all-FP16", "all-INT8", "PrecisionPilot"):
        d = m[m.method == name].sort_values("batch_size")
        if not len(d) or d.gpu_footprint_mb.isna().all():
            continue
        ls, lw, ms = _MEM_LINE[name]
        ax.plot(d.batch_size, d.gpu_footprint_mb, ls, marker="o", color=MEM_COLORS[name],
                lw=lw, ms=ms, mec=SURFACE, label=name, alpha=0.55 if name == "all-INT8" else 1)
        last = d.iloc[-1]
        key = round(float(last.gpu_footprint_mb))
        if key not in labelled:
            labelled.add(key)
            ax.annotate(f"{last.gpu_footprint_mb:.0f} MB", (last.batch_size,
                        last.gpu_footprint_mb), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT)
    ax.set_xscale("log", base=2)
    bss = sorted(m.batch_size.unique())
    ax.set_xticks(bss, [str(b) for b in bss])
    ax.set_xlabel("Batch size")
    ax.set_ylabel("GPU memory used by the engine (MB)")
    ax.set_title("Total run-time GPU memory (measured)")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_ylim(bottom=0)

    ax = axes[1]
    bs = max(bss)
    d = m[m.batch_size == bs].set_index("method").reindex(list(MEM_COLORS)).dropna(
        subset=["engine_mb"])
    y = np.arange(len(d))
    w = d.engine_mb.to_numpy()
    a = d.activation_memory_mb.to_numpy()
    other = np.maximum(d.gpu_footprint_mb.to_numpy() - w - a, 0)
    parts = [("Weights (engine)", w, SEQ_DARK), ("Activations", a, "#6aabf1"),
             ("Buffers + runtime", other, SEQ_LIGHT)]
    left = np.zeros(len(d))
    for label, v, color in parts:
        ax.barh(y, v, left=left, color=color, edgecolor=SURFACE, lw=2, height=0.6, label=label)
        left += np.nan_to_num(v)
    for yi, tot in zip(y, left):
        ax.text(tot + 1, yi, f"{tot:.0f} MB", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, d.index)
    ax.invert_yaxis()
    ax.set_xlabel("MB")
    ax.set_title(f"Where it goes, batch {bs}")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, left.max() * 1.25 if len(left) else 1)

    fp16 = m[(m.method == "all-FP16") & (m.batch_size == bs)].gpu_footprint_mb
    pilot = m[(m.method == "PrecisionPilot") & (m.batch_size == bs)].gpu_footprint_mb
    title = "Run-time GPU memory"
    if len(fp16) and len(pilot) and pd.notna(pilot.iloc[0]) and fp16.iloc[0]:
        title = (f"PrecisionPilot needs {100 * (1 - pilot.iloc[0] / fp16.iloc[0]):.0f}% less "
                 f"GPU memory than FP16 at batch {bs}")
    sub = "Weights halve with INT8; activations shrink too, so the saving grows with batch size."
    if "host_ram_mb" in m.columns and m.host_ram_mb.notna().any():
        sub += (f" Host RAM grows by at most {m.host_ram_mb.max():.1f} MB when an engine loads, "
                "for every layout: it does not depend on precision.")
    rect = _title(fig, title, sub)
    fig.tight_layout(rect=rect)
    return _save(fig, path)


# 6 ------------------------------------------------------------------ speedups
def _pilot_wins(h: pd.DataFrame) -> bool:
    """True if PrecisionPilot is at least as fast as every method that keeps the budget."""
    p = h[h.method == "PrecisionPilot"].speedup_vs_fp16
    others = h[(h.method != "PrecisionPilot") & h.feasible].speedup_vs_fp16
    return bool(len(p)) and bool((p.iloc[0] >= others.max() - 1e-9) if len(others) else True)


def plot_speedups(head: pd.DataFrame, path: Path, budgets: list[float]) -> Path:
    apply_style()
    methods = [("all-INT8", COLORS["exhaustive"]), ("Original method", COLORS["greedy-skip"]),
               ("PrecisionPilot", COLORS["pilot"])]
    fig, axes = plt.subplots(1, len(budgets), figsize=(5.4 * len(budgets), 3.9), sharey=True,
                             squeeze=False)
    for ax, b in zip(axes[0], budgets):
        h = head[np.isclose(head.budget_pp, b)]
        bss = sorted(h.batch_size.unique())
        x = np.arange(len(bss))
        width = 0.26
        for k, (name, color) in enumerate(methods):
            vals, feas = [], []
            for bs in bss:
                r = h[(h.batch_size == bs) & (h.method == name)]
                vals.append(r.speedup_vs_fp16.iloc[0] if len(r) else np.nan)
                feas.append(bool(r.feasible.iloc[0]) if len(r) else True)
            pos = x + (k - 1) * width
            bars = ax.bar(pos, vals, width=width - 0.03, color=color, edgecolor=SURFACE, lw=1.5,
                          label=name)
            for bar, v, f in zip(bars, vals, feas):
                if not f:
                    bar.set_hatch("///")
                    bar.set_alpha(0.45)
                if pd.notna(v):
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}×",
                            ha="center", fontsize=8, color=TEXT)
        ax.axhline(1, color=TEXT_2, lw=1, ls="--")
        ax.set_xticks(x, [f"batch {b}" for b in bss])
        ax.set_title(f"Accuracy budget {b:g} pp")
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("Measured speed-up over FP16")
    handles = [Patch(color=c, label=n) for n, c in methods]
    handles.append(Patch(facecolor="white", edgecolor=TEXT_2, hatch="///",
                         label="breaks the budget"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    for ax in axes[0]:
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    ok = head.groupby(["batch_size", "budget_pp"]).apply(_pilot_wins, include_groups=False)
    rect = _title(fig, "PrecisionPilot: the fastest measured layout that keeps accuracy"
                  if bool(ok.all()) else "Measured speed-up over FP16",
           "Full TensorRT engines on the GPU; dashed line = FP16 speed.")
    fig.tight_layout(rect=(rect[0], 0.08, rect[2], rect[3]))
    return _save(fig, path)


__all__ = ["plot_sensitivity", "plot_search_cost", "plot_layouts", "plot_latency_model",
           "plot_memory", "plot_speedups"]
