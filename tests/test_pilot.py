"""PrecisionPilot-specific pieces: KL-ranked search, shortlist, sensitivity statistics,
naive weight quantization and host-memory probing."""

import numpy as np
import pytest
import torch

from precisionpilot.experiments.accuracy import _spearman, sensitivity_table
from precisionpilot.latency.backends.base import host_rss_bytes
from precisionpilot.precision import all_fp16, cfg_to_str, one_hot
from precisionpilot.quant.fakequant import weight_scale_per_channel
from precisionpilot.search.common import Evaluator
from precisionpilot.search.greedy import greedy_dynamic, shortlist

N = 10


def _oracle(drops, savings, base_acc=95.0, base_lat=10.0):
    acc = lambda c: base_acc - sum(d for d, b in zip(drops, c) if b)  # noqa: E731
    lat = lambda c: base_lat - sum(s for s, b in zip(savings, c) if b)  # noqa: E731
    return acc, lat


def test_unit_cost_changes_the_order_but_not_the_budget_check():
    # unit 0 looks free by top-1 (noise) but changes the outputs a lot (KL); unit 1 the reverse
    drops = [0.0, 0.3] + [0.0] * 8
    savings = [1.0, 1.0] + [0.0] * 8
    acc, lat = _oracle(drops, savings)
    by_acc = greedy_dynamic(Evaluator(acc, lat, 95.0, 0.2), N, 0.01)
    kl = {0: 1.0, 1: 0.001, **{u: 0.5 for u in range(2, N)}}
    by_kl = greedy_dynamic(Evaluator(acc, lat, 95.0, 0.2), N, 0.01, unit_cost=kl, method="pilot")
    assert by_acc.method == "greedy-dyn" and by_kl.method == "pilot"
    assert by_acc.extra["trace"][0] == (0, "flip")
    assert by_kl.extra["trace"][0] == (1, "backoff")  # tried first, then rejected by the budget
    assert by_kl.drop_pp <= 0.2 and by_kl.config == "1" + "0" * 9


def test_shortlist_is_feasible_ordered_and_counted():
    drops = [0.5, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    savings = [3.0, 1.0, 2.0, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.0]
    acc, lat = _oracle(drops, savings)
    ev = Evaluator(acc, lat, 95.0, 0.2)
    pick = greedy_dynamic(ev, N, 0.01)
    before = ev.n_evals
    short = shortlist(ev, pick.cfg, N, k=4)
    assert short[0][0] == pick.config and len(short) == 4
    assert all(95.0 - a <= 0.2 + 1e-9 for _, _, a, _ in short)
    preds = [p for _, p, _, _ in short[1:]]
    assert preds == sorted(preds)                      # model order after the pick
    assert ev.n_evals >= before and short[-1][3] == ev.n_evals
    assert len({c for c, *_ in short}) == len(short)


def test_shortlist_stops_at_fp16_latency():
    acc, lat = _oracle([0.0] * N, [-1.0] * N)          # INT8 is slower everywhere
    ev = Evaluator(acc, lat, 95.0, 1.0)
    short = shortlist(ev, all_fp16(N), N, k=5)
    assert [c for c, *_ in short] == [cfg_to_str(all_fp16(N))]


def test_sensitivity_table_intervals_and_stability():
    rng = np.random.default_rng(0)
    n = 2000
    stats = {"fp32_correct": np.ones(n, bool), "fp32_pred": np.zeros(n, int),
             all_fp16(N): {"correct": np.ones(n, bool), "kl": np.zeros(n),
                           "flip": np.zeros(n, bool)}}
    for u in range(N):
        stats[one_hot(u, N)] = {"correct": rng.random(n) > 0.001 * u,
                                "kl": rng.exponential(1e-4 * (u + 1), n),
                                "flip": rng.random(n) < 0.001 * u}
    df, st = sensitivity_table(stats, [f"u{u}" for u in range(N)], N, n_boot=100)
    assert (df.kl_lo <= df.kl).all() and (df.kl <= df.kl_hi).all()
    assert (df.drop_lo <= df.drop_vs_fp16 + 1e-9).all()
    assert st["pp_per_image"] == pytest.approx(0.05)
    # KL scales cleanly with the unit index, so its ranking is far more stable than top-1's
    assert st["rank_stability_kl"] > 0.95
    assert st["rank_stability_kl"] > st["rank_stability_accuracy_drop"]


def test_spearman():
    assert _spearman(np.arange(5.0), np.arange(5.0)) == pytest.approx(1.0)
    assert _spearman(np.arange(5.0), -np.arange(5.0)) == pytest.approx(-1.0)


def test_naive_weight_scale_is_shared_across_channels():
    w = torch.randn(8, 4, 3, 3) * torch.linspace(0.1, 2.0, 8).view(8, 1, 1, 1)
    per_ch = weight_scale_per_channel(w, 0, "channel")
    per_t = weight_scale_per_channel(w, 0, "tensor")
    assert per_ch.shape == per_t.shape == (8,)
    assert torch.allclose(per_t, per_t[0].expand(8)) and per_t[0] == pytest.approx(
        float(per_ch.max()))
    with pytest.raises(ValueError):
        weight_scale_per_channel(w, 0, "group")


def test_host_rss_is_positive_or_unavailable():
    v = host_rss_bytes()
    assert v is None or v > 0
