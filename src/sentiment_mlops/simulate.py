"""Generate production-like traffic so drift monitoring can be demonstrated.

  local mode : runs the live ONNX model in-process and writes the prediction log
  http mode  : sends the requests to a running API (python -m sentiment_mlops.cli simulate --mode http)
"""
from __future__ import annotations

import logging

from .config import model_dir, path_from
from .predictor import SentimentPredictor
from .serving.prediction_log import PredictionLogger
from .synthetic import generate_reviews

log = logging.getLogger(__name__)


def simulate_traffic(cfg: dict, n: int, domain: str, seed: int, mode: str = "local", url: str = "http://localhost:8000") -> int:
    texts = generate_reviews(n=n, domain=domain, seed=seed)["text"].tolist()
    if mode == "http":
        import httpx

        with httpx.Client(base_url=url, timeout=10) as client:
            for i in range(0, len(texts), 50):
                client.post("/predict/batch", json={"texts": texts[i:i + 50]}).raise_for_status()
        return len(texts)

    predictor = SentimentPredictor(model_dir(cfg, "current"))
    pred_log = PredictionLogger(path_from(cfg, "predictions_log"), enabled=True, log_text=cfg["serving"]["log_text"])
    for i in range(0, len(texts), 200):
        chunk = texts[i:i + 200]
        pred_log.write(predictor.version, predictor.predict(chunk), chunk)
    return len(texts)
