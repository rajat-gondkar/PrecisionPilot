"""Demo web app: FastAPI backend serving precomputed results + live predictions.

Run:  python -m precisionpilot demo            (http://127.0.0.1:8000)

* ``/api/story``     everything the page draws, for one GPU: the 1,024-layout accuracy table,
                     both latency models, every real-engine measurement (latency + memory),
                     sensitivity, PrecisionPilot's final picks and the headline comparison
* ``/api/replay``    PrecisionPilot's search, step by step, for (gpu, batch size, budget)
* ``/api/samples``   CIFAR-10 test images
* ``/api/predict``   top-k predictions of FP32 vs a mixed-precision configuration
* ``/api/upload``    same, for an uploaded image
"""

import base64
import io
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from precisionpilot.analysis.compare import (
    final_picks,
    headline_table,
    load_gpu,
    measurements,
)
from precisionpilot.data import CIFAR10_CLASSES
from precisionpilot.latency.context import ContextLatencyTable
from precisionpilot.latency.lut import LatencyTable
from precisionpilot.model import UNIT_NAMES
from precisionpilot.precision import FP16, INT8, all_configs, cfg_to_str, str_to_cfg
from precisionpilot.search.common import Evaluator, TableAccuracy
from precisionpilot.search.greedy import greedy_dynamic, shortlist
from precisionpilot.utils import load_json

STATIC = Path(__file__).parent / "static"


def _num(v):
    """JSON-safe float (NaN -> None)."""
    if v is None:
        return None
    v = float(v)
    return None if np.isnan(v) else v


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: (_num(v) if isinstance(v, (float, np.floating)) else
                 int(v) if isinstance(v, (np.integer,)) else
                 bool(v) if isinstance(v, (np.bool_,)) else v)
             for k, v in row.items()} for row in df.to_dict("records")]


class DemoState:
    """Loads result files once; answers story / replay queries; lazily loads the model."""

    def __init__(self, cfg, results_dir: Path, fake: bool = False):
        self.cfg = cfg
        self.results = Path(results_dir)
        self.fake = fake
        acc = self.results / "accuracy"

        def opt_csv(path):
            return pd.read_csv(path, dtype={"config": str}) if path.exists() else None

        self.reference = load_json(acc / "reference.json") \
            if (acc / "reference.json").exists() else {}
        self.acc_df = opt_csv(acc / "accuracy_table.csv")
        self.table = TableAccuracy(dict(zip(self.acc_df.config, self.acc_df.val_acc))) \
            if self.acc_df is not None else None
        self.sensitivity = opt_csv(acc / "sensitivity.csv")
        self.stability = load_json(acc / "sensitivity_stability.json") \
            if (acc / "sensitivity_stability.json").exists() else None
        self.recipes = opt_csv(acc / "recipe_ablation.csv")
        self.final_test = opt_csv(acc / "final_test.csv")
        self.luts: dict[str, LatencyTable] = {}
        self.ctx: dict[str, ContextLatencyTable] = {}
        self.gpus: dict[str, dict] = {}
        for lut_path in sorted(self.results.glob("*/lut.csv")):
            gdir = lut_path.parent
            if not (gdir / "search_results.csv").exists():
                continue
            gpu = gdir.name
            self.luts[gpu] = LatencyTable.load(lut_path)
            if (gdir / "ctx_model.csv").exists():
                self.ctx[gpu] = ContextLatencyTable.load(gdir / "ctx_model.csv")
            self.gpus[gpu] = load_gpu(gdir)
        self._model_lock = threading.Lock()
        self._mm = None
        self._data = None

    @property
    def ready(self) -> bool:
        return self.table is not None and bool(self.luts) and "fp32_val_subset" in self.reference

    @property
    def unit_cost(self) -> dict[int, float] | None:
        s = self.sensitivity
        if s is None or "kl" not in s.columns:
            return None
        return dict(zip(s.unit.astype(int), s.kl.astype(float)))

    def latency_fn(self, gpu: str, bs: int):
        return (self.ctx[gpu] if gpu in self.ctx else self.luts[gpu]).latency_fn(bs)

    # ---------------------------------------------------------------- story
    def story(self, gpu: str | None = None) -> dict:
        if not self.ready:
            return {"ready": False}
        gpu = gpu or next(iter(self.gpus))
        g = self.gpus[gpu]
        lut = self.luts[gpu]
        bss = lut.batch_sizes
        params = []
        if "params" in lut.df.columns:
            p = lut.df.drop_duplicates("unit").sort_values("unit")
            params = [int(v) for v in p["params"]]
        acc = [None] * 1024
        for c, a in zip(self.acc_df.config, self.acc_df.val_acc):
            acc[int(c, 2)] = float(a)
        latency = {}
        for bs in bss:
            d = {"fp16": [lut.unit_ms(bs, u, FP16) for u in range(len(UNIT_NAMES))],
                 "int8": [lut.unit_ms(bs, u, INT8) for u in range(len(UNIT_NAMES))]}
            if gpu in self.ctx:
                d["context"] = [float(v) for v in self.ctx[gpu].models[bs].theta]
            latency[str(bs)] = d
        res = g["results"]
        budgets = sorted(float(b) for b in res.budget_pp.unique())
        sens = None
        if self.sensitivity is not None:
            keep = [c for c in ("unit", "name", "drop_vs_fp16", "drop_lo", "drop_hi", "kl",
                                "kl_lo", "kl_hi", "flip_pct", "n_images")
                    if c in self.sensitivity.columns]
            sens = _records(self.sensitivity[keep])
        recipes = None
        if self.recipes is not None:
            r = self.recipes[self.recipes.label == "all-int8"]
            recipes = _records(r[["recipe", "drop_vs_fp32", "kl", "flip_pct"]])
        meas = measurements(g)
        return {
            "ready": True, "gpu": gpu, "gpus": [{"id": k, "label": _gpu_label(k, v.gpu)}
                                                for k, v in self.luts.items()],
            "gpu_label": _gpu_label(gpu, lut.gpu),
            "units": list(UNIT_NAMES), "params": params, "batch_sizes": bss,
            "budgets": budgets, "main_budget": self.cfg.budget.main_pp,
            "reference": {k: v for k, v in self.reference.items()
                          if isinstance(v, (int, float))},
            "accuracy": acc, "latency": latency,
            "latency_model": "context" if gpu in self.ctx else "additive",
            "measured": _records(meas), "sensitivity": sens, "stability": self.stability,
            "recipes": recipes,
            "picks": _records(final_picks(g)),
            "headline": _records(headline_table(g, self.final_test)),
            "classes": list(CIFAR10_CLASSES),
        }

    # ---------------------------------------------------------------- replay
    def replay(self, gpu: str, bs: int, budget: float) -> dict:
        return _replay_cached(self, gpu, int(bs), round(float(budget), 2))

    # ---------------------------------------------------------------- predictions
    def _ensure_model(self):
        with self._model_lock:
            if self._mm is None:
                from precisionpilot.data import build_data
                from precisionpilot.model import load_model
                from precisionpilot.precision import build_mixed_model
                from precisionpilot.utils import get_device

                device = get_device()
                self._data = build_data(self.cfg, fake=self.fake, fake_size="tiny")
                model, _ = load_model(self.cfg, "cpu", allow_random=self.fake)
                calib_x, _ = self._data.get("calib")
                self._mm = build_mixed_model(model, self.cfg, calib_x, device, max_batches=2)
                self._device = device
        return self._mm

    def samples(self, n: int = 12) -> list[dict]:
        self._ensure_model()
        x, y = self._data.get("test")
        picked, seen = [], {}
        for i, label in enumerate(y):  # first images of each class, round-robin
            if seen.get(int(label), 0) < (n + 9) // 10:
                picked.append(i)
                seen[int(label)] = seen.get(int(label), 0) + 1
            if len(picked) >= n:
                break
        return [{"id": int(i), "label": CIFAR10_CLASSES[int(y[i])], "png": _png_b64(x[i])}
                for i in picked]

    def predict_array(self, img: np.ndarray, config: str, top_k: int = 3) -> dict:
        import torch

        from precisionpilot.data import preprocess

        mm = self._ensure_model()
        xb = torch.from_numpy(img[None]).permute(0, 3, 1, 2)
        with self._model_lock, torch.inference_mode():
            inp = preprocess(xb, self._device, self.cfg.data.image_size)
            p32 = torch.softmax(mm.fp32_forward(inp).float(), 1)[0].cpu().numpy()
            mm.set_config(str_to_cfg(config))
            pmx = torch.softmax(mm(inp).float(), 1)[0].cpu().numpy()
        return {"fp32": _topk(p32, top_k), "mixed": _topk(pmx, top_k), "config": config,
                "agree": int(p32.argmax()) == int(pmx.argmax())}

    def predict_sample(self, sample_id: int, config: str) -> dict:
        self._ensure_model()
        x, y = self._data.get("test")
        out = self.predict_array(x[sample_id], config)
        out["label"] = CIFAR10_CLASSES[int(y[sample_id])]
        return out


@lru_cache(maxsize=256)
def _replay_cached(state: DemoState, gpu: str, bs: int, budget: float) -> dict:
    """PrecisionPilot's search for one setting, as a list of steps the page can animate."""
    lat = state.latency_fn(gpu, bs)
    ref = state.reference["fp32_val_subset"]
    ev = Evaluator(state.table, lat, ref, budget)
    res = greedy_dynamic(ev, len(UNIT_NAMES), state.cfg.search.epsilon,
                         unit_cost=state.unit_cost, method="pilot")
    n_search = ev.n_evals
    short = shortlist(ev, res.cfg, len(UNIT_NAMES), k=state.cfg.search.shortlist_k)
    trace = {}
    for unit, what in res.extra.get("trace", []):
        trace.setdefault(what, []).append(unit)
    steps = []
    for i, h in enumerate(ev.history):
        phase = "scan" if i <= len(UNIT_NAMES) else ("search" if i < n_search else "shortlist")
        drop = ref - h.acc
        steps.append({"config": h.config, "phase": phase, "val_acc": h.acc,
                      "drop_pp": drop, "feasible": drop <= budget + 1e-9,
                      "predicted_ms": h.latency, "n_evals": h.n_evals})
    meas = measurements(state.gpus[gpu]) if gpu in state.gpus else pd.DataFrame()
    timed = []
    for c, pred, a, _ in short:
        m = meas[(meas.batch_size == bs) & (meas.config == c)] if len(meas) else meas
        timed.append({"config": c, "predicted_ms": pred, "drop_pp": ref - a,
                      "measured_ms": _num(m.measured_ms.iloc[0]) if len(m) else None})
    known = [t for t in timed if t["measured_ms"] is not None]
    final = min(known, key=lambda t: t["measured_ms"])["config"] if known else res.config
    best = min(all_configs(len(UNIT_NAMES)),
               key=lambda c: (lat(c) if ev.drop(state.table(c)) <= budget + 1e-9
                              else float("inf")))
    return {"gpu": gpu, "batch_size": bs, "budget": budget, "reference_acc": ref,
            "steps": steps, "search_evals": n_search, "total_evals": ev.n_evals,
            "pick": res.config, "shortlist": timed, "final": final,
            "optimum": cfg_to_str(best), "optimum_ms": lat(best), "space": 1024}


def _gpu_label(slug: str, name: str) -> str:
    return {"rtx3050ti": "RTX 3050 Ti", "t4": "Tesla T4", "mockampere": "Mock Ampere",
            "mockturing": "Mock Turing"}.get(slug, name or slug)


def _topk(p: np.ndarray, k: int) -> list[dict]:
    idx = np.argsort(-p)[:k]
    return [{"label": CIFAR10_CLASSES[int(i)], "prob": float(p[i])} for i in idx]


def _png_b64(img: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def image_bytes_to_cifar(data: bytes) -> np.ndarray:
    """Centre-crop to a square and resize to 32x32 RGB (the model's native input)."""
    from PIL import Image

    im = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(im.resize((32, 32), Image.BICUBIC), dtype=np.uint8)


def create_app(state: DemoState):
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="PrecisionPilot demo")

    def _check_cfg(config: str) -> str:
        if len(config) != len(UNIT_NAMES) or set(config) - {"0", "1"}:
            raise HTTPException(400, "config must be a 10-character 0/1 string")
        return config

    @app.get("/api/story")
    def story(gpu: str | None = None):
        if gpu is not None and gpu not in state.gpus:
            raise HTTPException(404, f"unknown gpu {gpu}")
        return state.story(gpu)

    @app.get("/api/replay")
    def replay(gpu: str, batch_size: int, budget: float):
        if not state.ready:
            raise HTTPException(409, "No results yet: run the accuracy and GPU stages first.")
        if gpu not in state.luts:
            raise HTTPException(404, f"unknown gpu {gpu}")
        if batch_size not in state.luts[gpu].batch_sizes:
            raise HTTPException(404, f"batch size {batch_size} not measured on {gpu}")
        if not 0 <= budget <= 10:
            raise HTTPException(400, "budget must be between 0 and 10 pp")
        return state.replay(gpu, batch_size, budget)

    @app.get("/api/samples")
    def samples(n: int = 12):
        try:
            return state.samples(max(1, min(n, 30)))
        except FileNotFoundError as e:
            raise HTTPException(409, str(e)) from e

    @app.get("/api/predict")
    def predict(sample_id: int, config: str):
        try:
            return state.predict_sample(sample_id, _check_cfg(config))
        except FileNotFoundError as e:
            raise HTTPException(409, str(e)) from e
        except IndexError as e:
            raise HTTPException(404, "unknown sample") from e

    @app.post("/api/upload")
    async def upload(config: str, file: UploadFile = File(...)):
        data = await file.read()
        if len(data) > 8 * 1024 * 1024:
            raise HTTPException(413, "image too large (max 8 MB)")
        try:
            img = image_bytes_to_cifar(data)
        except Exception as e:  # noqa: BLE001 - any decode failure is a client error
            raise HTTPException(400, "could not read image") from e
        out = state.predict_array(img, _check_cfg(config))
        out["png"] = _png_b64(img)
        return out

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def serve(cfg, results_dir: Path, host: str = "127.0.0.1", port: int = 8000,
          fake: bool = False) -> None:
    import uvicorn

    app = create_app(DemoState(cfg, results_dir, fake=fake))
    print(f"PrecisionPilot demo on http://{host}:{port}  (results: {results_dir})")
    uvicorn.run(app, host=host, port=port, log_level="warning")
