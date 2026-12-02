import io

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from precisionpilot.config import load_config  # noqa: E402
from precisionpilot.demo.server import DemoState, create_app, image_bytes_to_cifar  # noqa: E402


@pytest.fixture(scope="module")
def client(smoke_results):
    results, _ = smoke_results
    cfg = load_config(overrides=["data.image_size=16", "data.eval_batch_size=32",
                                 "quant.calib_batches=1"])
    return TestClient(create_app(DemoState(cfg, results, fake=True)))


def test_index_and_static(client):
    r = client.get("/")
    assert r.status_code == 200 and "PrecisionPilot" in r.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_story(client):
    s = client.get("/api/story").json()
    assert s["ready"] is True
    assert {g["id"] for g in s["gpus"]} == {"mockampere", "mockturing"}
    assert len(s["units"]) == 10 and len(s["accuracy"]) == 1024
    assert s["main_budget"] == 1.0
    for bs in s["batch_sizes"]:
        lat = s["latency"][str(bs)]
        assert len(lat["fp16"]) == 10 and len(lat["int8"]) == 10
    assert s["picks"] and s["headline"]
    assert {h["method"] for h in s["headline"]} >= {"all-FP16", "all-INT8", "PrecisionPilot"}
    other = next(g["id"] for g in s["gpus"] if g["id"] != s["gpu"])
    assert client.get("/api/story", params={"gpu": other}).json()["gpu"] == other
    assert client.get("/api/story", params={"gpu": "nope"}).status_code == 404


def test_replay(client):
    r = client.get("/api/replay", params={"gpu": "mockampere", "batch_size": 32, "budget": 1.0})
    assert r.status_code == 200
    rep = r.json()
    phases = [st["phase"] for st in rep["steps"]]
    assert phases[:11] == ["scan"] * 11          # all-FP16 + one block at a time
    assert phases == sorted(phases, key=["scan", "search", "shortlist"].index)
    assert rep["total_evals"] >= rep["search_evals"] >= 11
    assert rep["total_evals"] < 1024
    configs = [c["config"] for c in rep["shortlist"]]
    assert rep["pick"] in configs and rep["final"] in configs
    assert all(len(st["config"]) == 10 for st in rep["steps"])


def test_replay_errors(client):
    q = {"gpu": "mockampere", "batch_size": 32, "budget": 1.0}
    assert client.get("/api/replay", params={**q, "gpu": "nope"}).status_code == 404
    assert client.get("/api/replay", params={**q, "batch_size": 7}).status_code == 404
    assert client.get("/api/replay", params={**q, "budget": 99}).status_code == 400


def test_samples_and_predict(client):
    samples = client.get("/api/samples", params={"n": 4}).json()
    assert len(samples) == 4 and samples[0]["png"].startswith("data:image/png;base64,")
    r = client.get("/api/predict", params={"sample_id": samples[0]["id"],
                                           "config": "0111111110"})
    assert r.status_code == 200
    out = r.json()
    assert len(out["fp32"]) == 3 and len(out["mixed"]) == 3
    assert abs(sum(p["prob"] for p in out["fp32"])) <= 1.0 + 1e-6
    assert client.get("/api/predict", params={"sample_id": 0,
                                              "config": "012"}).status_code == 400


def test_upload(client):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.full((50, 80, 3), 200, dtype=np.uint8)).save(buf, format="PNG")
    r = client.post("/api/upload", params={"config": "0000000000"},
                    files={"file": ("x.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200 and r.json()["agree"] is True
    bad = client.post("/api/upload", params={"config": "0000000000"},
                      files={"file": ("x.png", b"not an image", "image/png")})
    assert bad.status_code == 400


def test_image_preprocessing_is_square_32():
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.zeros((40, 100, 3), dtype=np.uint8)).save(buf, format="JPEG")
    assert image_bytes_to_cifar(buf.getvalue()).shape == (32, 32, 3)


def test_not_ready_state(tmp_path):
    cfg = load_config()
    c = TestClient(create_app(DemoState(cfg, tmp_path)))
    assert c.get("/api/story").json()["ready"] is False
    assert c.get("/api/replay", params={"gpu": "x", "batch_size": 1,
                                        "budget": 1}).status_code == 409
