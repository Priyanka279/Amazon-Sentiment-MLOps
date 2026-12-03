"""FastAPI service.

  POST /predict         one review
  POST /predict/batch   up to serving.max_batch_size reviews
  GET  /health          liveness + which model is loaded
  GET  /model/info      metadata and training metrics of the live model
  POST /model/reload    force a reload (also happens automatically after a promotion)
  GET  /metrics         Prometheus metrics

Run:  uvicorn sentiment_mlops.serving.app:create_app --factory --port 8000
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from ..config import load_config, model_dir, path_from
from ..predictor import SentimentPredictor
from ..text import normalize_text
from .prediction_log import PredictionLogger

log = logging.getLogger("sentiment_api")

PREDICTIONS = Counter("sentiment_predictions_total", "Predictions served", ["label"])
LATENCY = Histogram("sentiment_request_latency_seconds", "Inference latency per request",
                    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0))
SCORE = Histogram("sentiment_score", "Predicted positive probability", buckets=[i / 10 for i in range(1, 11)])
OOV = Histogram("sentiment_oov_rate", "Share of tokens unseen by the model", buckets=(0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.0))
MODEL_INFO = Gauge("sentiment_model_info", "Live model version (value is always 1)", ["version"])
ERRORS = Counter("sentiment_errors_total", "Failed requests", ["reason"])


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000, examples=["Great coffee, arrived fast and tastes fresh."])


class BatchRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=100)


class PredictResponse(BaseModel):
    label: Literal["positive", "negative"]
    score: float = Field(description="Probability the review is positive")
    confidence: float = Field(description="Probability of the predicted label")
    model_version: str
    latency_ms: float


class BatchResponse(BaseModel):
    predictions: list[PredictResponse]
    model_version: str
    latency_ms: float


class ModelStore:
    """Holds the live predictor and hot-reloads it when a new model is promoted."""

    def __init__(self, directory: Path, check_seconds: float):
        self.directory, self.check_seconds = directory, check_seconds
        self.predictor: SentimentPredictor | None = None
        self._mtime: float | None = None
        self._last_check = 0.0
        self._lock = threading.Lock()

    def _meta_mtime(self) -> float | None:
        try:
            return (self.directory / "metadata.json").stat().st_mtime
        except OSError:
            return None

    def load(self) -> bool:
        with self._lock:
            mtime = self._meta_mtime()
            if mtime is None:
                self.predictor, self._mtime = None, None
                return False
            try:
                self.predictor = SentimentPredictor(self.directory)
            except Exception:
                log.exception("failed to load model from %s; keeping previous model", self.directory)
                return self.predictor is not None
            self._mtime = mtime
            MODEL_INFO.clear()
            MODEL_INFO.labels(version=self.predictor.version).set(1)
            log.info("loaded model %s", self.predictor.version)
            return True

    def get(self) -> SentimentPredictor | None:
        now = time.monotonic()
        if now - self._last_check >= self.check_seconds:
            self._last_check = now
            if self._meta_mtime() != self._mtime:
                self.load()
        return self.predictor


def create_app(cfg: dict | None = None) -> FastAPI:
    cfg = cfg or load_config()
    s = cfg["serving"]
    store = ModelStore(model_dir(cfg, "current"), s["reload_check_seconds"])
    pred_log = PredictionLogger(path_from(cfg, "predictions_log"), enabled=s["log_predictions"], log_text=s["log_text"])

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if not store.load():
            log.warning("no model in %s yet; /predict returns 503 until one is promoted", store.directory)
        yield

    app = FastAPI(title="Amazon review sentiment API", version="1.0.0", lifespan=lifespan)
    app.state.store = store

    def require_model() -> SentimentPredictor:
        predictor = store.get()
        if predictor is None:
            ERRORS.labels(reason="no_model").inc()
            raise HTTPException(status_code=503, detail="No model loaded. Train and promote one first (make demo).")
        return predictor

    def admin(x_admin_token: str | None = Header(default=None)) -> None:
        expected = os.environ.get("ADMIN_TOKEN")
        if expected and x_admin_token != expected:
            raise HTTPException(status_code=401, detail="invalid admin token")

    def run(predictor: SentimentPredictor, texts: list[str]) -> tuple[list[PredictResponse], float]:
        max_chars = s["max_text_chars"]
        if any(len(t) > max_chars for t in texts):
            raise HTTPException(status_code=422, detail=f"text longer than {max_chars} characters")
        if any(not normalize_text(t) for t in texts):
            raise HTTPException(status_code=422, detail="text must contain at least one word")
        start = time.perf_counter()
        preds = predictor.predict(texts)
        elapsed = time.perf_counter() - start
        LATENCY.observe(elapsed)
        per_item_ms = elapsed * 1000 / len(preds)
        out = []
        for p in preds:
            PREDICTIONS.labels(label=p.label).inc()
            SCORE.observe(p.score)
            OOV.observe(p.oov_rate)
            out.append(PredictResponse(label=p.label, score=round(p.score, 6),
                                       confidence=round(p.score if p.label == "positive" else 1 - p.score, 6),
                                       model_version=predictor.version, latency_ms=round(per_item_ms, 3)))
        pred_log.write(predictor.version, preds, texts)
        return out, elapsed * 1000

    @app.get("/health")
    def health():
        predictor = store.get()
        return {"status": "ok", "model_loaded": predictor is not None, "model_version": predictor.version if predictor else None}

    @app.get("/model/info")
    def model_info(predictor: SentimentPredictor = Depends(require_model)):
        metrics_file = predictor.model_dir / "metrics.json"
        metrics = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {}
        return {"metadata": predictor.metadata, "training": metrics}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, predictor: SentimentPredictor = Depends(require_model)):
        results, _ = run(predictor, [req.text])
        return results[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(req: BatchRequest, predictor: SentimentPredictor = Depends(require_model)):
        if len(req.texts) > s["max_batch_size"]:
            raise HTTPException(status_code=422, detail=f"batch larger than {s['max_batch_size']}")
        results, total_ms = run(predictor, req.texts)
        return BatchResponse(predictions=results, model_version=predictor.version, latency_ms=round(total_ms, 3))

    @app.post("/model/reload", dependencies=[Depends(admin)])
    def reload_model():
        if not store.load():
            raise HTTPException(status_code=404, detail="no model found to load")
        return {"status": "reloaded", "model_version": store.predictor.version}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
