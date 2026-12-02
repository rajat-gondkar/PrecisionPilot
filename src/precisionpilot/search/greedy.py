"""Sensitivity-guided greedy search (outline §6.4) — the proposed method.

1. Sensitivity scan: 1 + N evaluations (all-FP16 and each unit alone in INT8).
2. Score units by *latency saved per accuracy point lost* on the target GPU / batch size.
3. Start from all-FP16 and flip units to INT8 in score order. When a flip would exceed the
   budget, back it off and either
     * ``"skip"`` (default) — continue with the next unit, or
     * ``"stop"`` — stop immediately (the cheapest variant).
   Units whose INT8 version is not faster are never flipped.
4. (Optional) pairwise-swap local search refinement, see :mod:`local_search`.

The final test-set check is done by the caller (experiments), never inside the search.
"""

from __future__ import annotations

from precisionpilot.precision import FP16, INT8, all_fp16
from precisionpilot.search.common import Evaluator, SearchResult, make_result
from precisionpilot.search.sensitivity import score_units, sensitivity_scan


def greedy_search(ev: Evaluator, n_units: int = 10, epsilon: float = 0.01,
                  on_violation: str = "skip", local_search: bool = False,
                  local_max_evals: int | None = None) -> SearchResult:
    if on_violation not in {"skip", "stop"}:
        raise ValueError("on_violation must be 'skip' or 'stop'")
    sens = sensitivity_scan(ev, n_units)
    ranked = score_units(sens, epsilon)
    cfg = list(all_fp16(n_units))
    trace = []
    for row in ranked.itertuples():
        if row.score == float("-inf"):
            break  # remaining units are not faster in INT8
        cand = list(cfg)
        cand[int(row.unit)] = INT8
        if ev.latency(cand) >= ev.latency(cfg):
            trace.append((int(row.unit), "no-gain"))
            continue
        if ev.feasible(cand):
            cfg = cand
            trace.append((int(row.unit), "flip"))
        else:
            trace.append((int(row.unit), "backoff"))
            if on_violation == "stop":
                break
    method = f"greedy-{on_violation}"
    extra = {"ranking": ranked["unit"].astype(int).tolist(),
             "scores": ranked["score"].tolist(), "trace": trace,
             "sensitivity_evals": n_units + 1}
    if local_search:
        from precisionpilot.search.local_search import pairwise_local_search

        before = tuple(cfg)
        cfg = list(pairwise_local_search(ev, tuple(cfg), max_evals=local_max_evals))
        method += "+ls"
        extra["local_search_changed"] = tuple(cfg) != before
    if not ev.feasible(cfg):  # can only happen if all-FP16 itself breaks the budget
        cfg = list(all_fp16(n_units))
    extra["fp16_units"] = [i for i, b in enumerate(cfg) if b == FP16]
    return make_result(method, ev, tuple(cfg), **extra)


def greedy_dynamic(ev: Evaluator, n_units: int = 10, epsilon: float = 0.01,
                   unit_cost: dict[int, float] | None = None,
                   method: str = "greedy-dyn") -> SearchResult:
    """Context-aware greedy: re-score every unit in the *current* configuration at each step.

    The static greedy above ranks units once, by their isolated saving. With a latency model that
    is not additive (a unit's benefit depends on its neighbours, e.g. an INT8 stem only pays off
    once ``layer1.0`` is INT8 as well), that ranking is stale after the first flip. Here:

    1. sensitivity scan (1 + N evaluations) gives each unit's accuracy cost ``d_u``;
    2. at each step, for every unit still in FP16 and not banned, the *marginal* latency gain
       ``g_u = L(cfg) - L(cfg + u)`` is read from the latency model (free, no evaluation);
    3. the unit with the best ``g_u / max(d_u, eps)`` among those with ``g_u > 0`` is tried; if the
       budget still holds it is kept, otherwise it is banned;
    4. if no single flip gains anything, look one step ahead at adjacent *pairs* (a run of two INT8
       units pays the conversion cost once instead of twice);
    5. stop when neither a unit nor a pair has a positive marginal gain.

    Cost: 1 + N sensitivity evaluations plus one per flip or ban (a few dozen at most). With an
    additive latency model the order is identical to :func:`greedy_search`.

    ``unit_cost`` replaces the accuracy drop as each unit's cost ``d_u`` (PrecisionPilot passes
    the mean KL divergence from the same 1 + N scan evaluations: a continuous signal, where
    top-1 drops of a few images are mostly noise). Costs are floored at 1% of the largest one.
    """
    sens = sensitivity_scan(ev, n_units)
    if unit_cost is not None:
        floor = max(max(unit_cost.values()), 1e-12) * 0.01
        cost = {int(u): max(float(c), floor) for u, c in unit_cost.items()}
    else:
        cost = dict(zip(sens["unit"].astype(int), sens["drop_vs_fp16"].clip(lower=epsilon)))
    cfg = list(all_fp16(n_units))
    banned: set[int] = set()
    banned_pairs: set[tuple[int, int]] = set()
    trace = []
    while True:
        cur = ev.latency(cfg)
        cands = []
        for u in range(n_units):
            if cfg[u] == INT8 or u in banned:
                continue
            cand = list(cfg)
            cand[u] = INT8
            gain = cur - ev.latency(cand)
            if gain > 1e-12:
                cands.append((gain / cost[u], gain, -u, u, cand))
        if not cands:
            # No single flip helps. A run of two adjacent INT8 units pays the conversion cost
            # once instead of twice, so look one step ahead at adjacent pairs.
            for u in range(n_units - 1):
                if cfg[u] == INT8 or cfg[u + 1] == INT8 or (u, u + 1) in banned_pairs:
                    continue
                cand = list(cfg)
                cand[u] = cand[u + 1] = INT8
                gain = cur - ev.latency(cand)
                if gain > 1e-12:
                    cands.append((gain / (cost[u] + cost[u + 1]), gain, -u, (u, u + 1), cand))
            if not cands:
                break
            cands.sort(reverse=True)
            _, _, _, pair, cand = cands[0]
            if ev.feasible(cand):
                cfg = cand
                trace.append((pair, "flip-pair"))
            else:
                banned_pairs.add(pair)
                trace.append((pair, "backoff-pair"))
            continue
        cands.sort(reverse=True)
        _, _, _, u, cand = cands[0]
        if ev.feasible(cand):
            cfg = cand
            trace.append((u, "flip"))
        else:
            banned.add(u)
            trace.append((u, "backoff"))
    if not ev.feasible(cfg):
        cfg = list(all_fp16(n_units))
    return make_result(method, ev, tuple(cfg), trace=trace,
                       sensitivity_evals=n_units + 1,
                       fp16_units=[i for i, b in enumerate(cfg) if b == FP16])


def shortlist(ev: Evaluator, pick, n_units: int = 10, k: int = 5,
              max_extra_evals: int = 30) -> list[tuple[str, float, float, int]]:
    """PrecisionPilot step 4: candidates worth timing on the real engine.

    The search's pick plus the configurations the latency model predicts to be fastest that also
    pass the accuracy check, checked in predicted-latency order (each check is one counted
    evaluation, at most ``max_extra_evals``) until there are ``k`` candidates. A configuration
    that puts in INT8 every unit of one already known to break the budget is skipped without an
    evaluation (quantizing *more* is assumed not to recover accuracy). The caller times
    every candidate on real hardware and keeps the fastest, which protects the final choice
    against latency-model errors.

    Returns ``(config, predicted_ms, val_acc, n_evals_so_far)`` tuples, the pick first.
    """
    from itertools import product

    from precisionpilot.precision import cfg_to_str

    def mask(c) -> int:
        return int("".join(map(str, c)), 2)

    pick = tuple(pick)
    out = [(cfg_to_str(pick), ev.latency(pick), ev.accuracy(pick), ev.n_evals)]
    start = ev.n_evals
    bad = [mask(c) for c in ev.evaluated() if not ev.feasible(c)]
    for cfg in sorted(product((0, 1), repeat=n_units), key=ev.latency):
        if len(out) >= k or ev.n_evals - start >= max_extra_evals:
            break
        if cfg == pick:
            continue
        if ev.latency(cfg) >= ev.latency(all_fp16(n_units)):
            break                         # not faster than doing nothing: stop looking
        m = mask(cfg)
        if any(b & m == b for b in bad):
            continue                      # contains a known-bad set of INT8 units
        if ev.feasible(cfg):
            out.append((cfg_to_str(cfg), ev.latency(cfg), ev.accuracy(cfg), ev.n_evals))
        else:
            bad.append(m)
    return out
