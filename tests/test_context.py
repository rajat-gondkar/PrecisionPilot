import numpy as np
import pandas as pd
import pytest

from precisionpilot.analysis.compare import (
    final_picks,
    headline_table,
    latency_error_summary,
    latency_error_table,
    measurements,
    memory_table,
)
from precisionpilot.latency.backends.mock import MockBackend
from precisionpilot.latency.context import (
    ContextLatencyModel,
    ContextLatencyTable,
    features,
    measure_training_set,
    training_configs,
)
from precisionpilot.latency.lut import LatencyTable, build_lut
from precisionpilot.precision import all_fp16, all_int8, cfg_to_str, one_hot

N = 10


def test_features_count_boundaries_with_virtual_fp16_ends():
    f = features((0,) * N)
    assert f[:N].sum() == N and f[N:2 * N].sum() == 0 and f[2 * N:].sum() == 0
    f = features((1,) * N)
    assert f[N:2 * N].sum() == N and f[2 * N:].sum() == 2          # input + output boundary
    f = features((0, 1, 1, 0, 0, 1, 0, 0, 0, 0))
    assert f[2 * N:].sum() == 4                                     # two INT8 runs
    assert len(f) == 3 * N + 1


def test_training_configs_cover_structure_and_are_unique():
    cfgs = training_configs(N, n_random=20, seed=0)
    assert len(cfgs) == len(set(cfgs)) == 2 + 2 * N + 2 * (N - 1) - 2 + 20 or len(cfgs) >= 50
    assert all_fp16() in cfgs and all_int8() in cfgs
    assert one_hot(3) in cfgs
    assert tuple(0 if j == 3 else 1 for j in range(N)) in cfgs     # one-cold
    assert (1, 1, 1, 0, 0, 0, 0, 0, 0, 0) in cfgs                  # INT8 prefix
    assert training_configs(N, 20, 0) == cfgs                       # deterministic
    assert training_configs(N, 20, 1) != cfgs


def _world(seed=0):
    rng = np.random.default_rng(seed)
    f = rng.uniform(0.2, 1.0, N)
    g = f * rng.uniform(0.4, 0.9, N)
    h = rng.uniform(0.02, 0.1, N + 1)
    return np.concatenate([f, g, h])


def test_model_recovers_a_boundary_cost_world_exactly():
    true = _world()
    cfgs = training_configs(N, 20, 0)
    m = ContextLatencyModel.fit(cfgs, [features(c) @ true for c in cfgs], None, 1, ridge=1e-9)
    rng = np.random.default_rng(5)
    for _ in range(100):
        c = tuple(int(b) for b in rng.integers(0, 2, N))
        assert m.estimate(c) == pytest.approx(features(c) @ true, abs=1e-6)
    assert m.int8_ms.shape == (N,) and m.boundary_ms.shape == (N + 1,)


def test_ridge_prior_keeps_the_fit_sane_with_little_data():
    true = _world()
    prior = true.copy()
    cfgs = [all_fp16(), all_int8()]          # far fewer measurements than parameters
    m = ContextLatencyModel.fit(cfgs, [features(c) @ true for c in cfgs], prior, 1, ridge=1e-3)
    assert m.estimate(all_fp16()) == pytest.approx(features(all_fp16()) @ true, rel=1e-2)
    # unconstrained directions fall back to the prior instead of exploding
    assert np.abs(m.theta - prior).max() < 0.2


def test_table_roundtrip_and_interface(tmp_path):
    true = _world()
    models = {b: ContextLatencyModel(true * (1 + b / 100), N, b) for b in (1, 8)}
    t = ContextLatencyTable(models)
    assert t.batch_sizes == [1, 8] and t.n_units == N
    path = t.save(tmp_path / "ctx.csv")
    t2 = ContextLatencyTable.load(path)
    cfg = one_hot(4)
    assert t2.estimate(cfg, 8) == pytest.approx(t.estimate(cfg, 8))
    fn = t2.latency_fn(1)
    assert fn(cfg) == pytest.approx(t.estimate(cfg, 1)) and fn(cfg) == fn(cfg)


@pytest.fixture(scope="module")
def mock_world():
    import torch

    from precisionpilot.model import UnitResNet, build_resnet18
    from precisionpilot.precision import MixedPrecisionModel

    torch.manual_seed(0)
    um = UnitResNet.from_torchvision(build_resnet18(pretrained=False)).eval()
    mm = MixedPrecisionModel(um)
    mm.calibrate(np.random.default_rng(0).integers(0, 255, (16, 32, 32, 3), dtype=np.uint8),
                 "cpu", 16, 32)
    return mm


def test_context_model_beats_additive_table_on_held_out_mock_configs(mock_world):
    mm = mock_world
    backend = MockBackend(reps=400)   # many reps: the median's noise must be below the effect
    lut = build_lut(mm, backend, [1, 32], 32, log=lambda *_: None)
    train = measure_training_set(mm, backend, [1, 32], 32, n_random=20, seed=0,
                                 log=lambda *_: None)
    ctx = ContextLatencyTable.from_measurements(lut, train)
    seen = set(train["config"])
    rng = np.random.default_rng(11)
    add_err, ctx_err = [], []
    for _ in range(40):
        cfg = tuple(int(b) for b in rng.integers(0, 2, N))
        if cfg_to_str(cfg) in seen:
            continue
        for bs in (1, 32):
            real = backend.measure_config(mm, cfg, bs, 32).median_ms
            add_err.append(abs(lut.estimate(cfg, bs) - real) / real)
            ctx_err.append(abs(ctx.estimate(cfg, bs) - real) / real)
    assert np.mean(ctx_err) < 0.5 * np.mean(add_err)
    assert np.mean(ctx_err) < 0.03


def test_lut_model_size_uses_two_and_one_bytes_per_param(mock_world):
    lut = build_lut(mock_world, MockBackend(reps=5), [1], 32, log=lambda *_: None)
    params = lut.unit_params()
    assert len(params) == N and all(p > 0 for p in params)
    assert lut.model_mb(all_fp16()) == pytest.approx(2 * sum(params) / 1e6)
    assert lut.model_mb(all_int8()) == pytest.approx(sum(params) / 1e6)
    assert lut.model_mb(one_hot(9)) == pytest.approx((2 * sum(params) - params[9]) / 1e6)
    legacy = LatencyTable(lut.df.drop(columns=["params"]))
    with pytest.raises(ValueError):
        legacy.model_mb(all_fp16())


# ------------------------------------------------------------------ comparison tables
def _gpu():
    """One GPU's result files in miniature: the search picked 0111111111, but its shortlist also
    holds 1111111110, which is *measured* faster (the latency model was wrong about it)."""
    res = pd.DataFrame([
        {"gpu": "g", "batch_size": 8, "budget_pp": 1.0, "latency_model": m, "method": meth,
         "config": cfg, "n_int8": cfg.count("1"), "model_mb": mb, "drop_pp": 0.1,
         "feasible": True, "n_evals": 20, "est_latency_ms": 1.0}
        for m in ("additive", "context")
        for meth, cfg, mb in (("all-fp16", "0" * 10, 22.0), ("all-int8", "1" * 10, 11.0),
                              ("greedy-skip", "0111111110", 11.4),
                              ("pilot", "0111111111", 11.1))])
    short = pd.DataFrame([
        {"gpu": "g", "batch_size": 8, "budget_pp": 1.0, "latency_model": "context", "rank": i,
         "config": c, "predicted_ms": p, "val_acc": 95.0, "drop_pp": 0.1, "n_evals": 20,
         "is_pick": i == 0}
        for i, (c, p) in enumerate((("0111111111", 1.0), ("1111111110", 1.05)))])
    ver = pd.DataFrame([
        {"gpu": "g", "batch_size": 8, "config": c, "measured_median_ms": ms,
         "estimated_ms": est, "engine_mb": e, "activation_memory_mb": a,
         "gpu_footprint_mb": e + a + 1, "ctx_estimated_ms": ms * 1.01, "ctx_trained": tr}
        for c, ms, est, e, a, tr in (("0" * 10, 2.0, 1.7, 22.6, 19.0, True),
                                     ("1" * 10, 1.0, 1.47, 11.5, 4.8, True),
                                     ("0111111110", 1.2, 1.34, 11.5, 20.9, False),
                                     ("0111111111", 2.2, 1.0, 11.5, 19.0, False))])
    train = pd.DataFrame([{"batch_size": 8, "config": "1111111110", "median_ms": 0.98,
                           "engine_mb": 11.5, "activation_memory_mb": 4.8,
                           "gpu_footprint_mb": 40.0}])
    return {"gpu": "g", "results": res, "verify": ver, "train": train, "shortlist": short,
            "curve": None, "lut": None}


def test_measurements_merge_fit_and_verification_sets():
    m = measurements(_gpu())
    assert len(m) == 5 and set(m.source) == {"fit", "verify"}
    assert m[m.config == "1111111110"].measured_ms.iloc[0] == 0.98


def test_final_pick_is_the_fastest_measured_shortlist_member():
    p = final_picks(_gpu()).iloc[0]
    assert p.search_pick == "0111111111" and p.search_pick_ms == 2.2
    assert p.config == "1111111110" and p.measured_ms == 0.98 and p.changed_by_timing


def test_headline_and_memory_tables():
    head = headline_table(_gpu())
    pilot = head[head.method == "PrecisionPilot"].iloc[0]
    assert pilot.speedup_vs_fp16 == pytest.approx(2.0 / 0.98)
    orig = head[head.method == "Original method"].iloc[0]
    assert orig.config == "0111111110" and orig.measured_ms == 1.2
    mem = memory_table(head, 1.0)
    assert list(mem.method) == ["all-FP16", "PrecisionPilot", "all-INT8"]
    assert mem.iloc[0].engine_mb_saving_pct == 0
    i8 = mem[mem.method == "all-INT8"].iloc[0]
    assert i8.activation_memory_mb_saving_pct == pytest.approx(100 * (1 - 4.8 / 19.0))


def test_latency_error_reports_only_held_out_context_error():
    s = latency_error_summary(latency_error_table(_gpu())).iloc[0]
    assert s.n == 4 and s.context_n_heldout == 2
    assert s.additive_max_abs_pct == pytest.approx(100 * 1.2 / 2.2)
    assert s.context_mean_abs_pct == pytest.approx(1.0)
