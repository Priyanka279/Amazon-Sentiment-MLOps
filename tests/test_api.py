import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from sentiment_mlops.promote import promote
from sentiment_mlops.serving.app import create_app
from sentiment_mlops.train import train
from tests.conftest import make_cfg


def test_api_without_model_is_healthy_but_503_on_predict(tmp_path):
    with TestClient(create_app(make_cfg(tmp_path, n=100))) as client:
        assert client.get("/health").json() == {"status": "ok", "model_loaded": False, "model_version": None}
        assert client.post("/predict", json={"text": "great"}).status_code == 503


def test_predict_batch_validation_and_logging(promoted_cfg):
    log = Path(promoted_cfg["paths"]["predictions_log"])
    log.unlink(missing_ok=True)
    with TestClient(create_app(promoted_cfg)) as client:
        assert client.get("/health").json()["model_loaded"] is True

        pos = client.post("/predict", json={"text": "Absolutely love it, works perfectly and tastes amazing!"}).json()
        neg = client.post("/predict", json={"text": "Terrible quality, complete waste of money, tastes stale"}).json()
        assert pos["label"] == "positive" and neg["label"] == "negative"
        assert 0.5 <= pos["confidence"] <= 1 and pos["score"] > 0.5 > neg["score"]

        batch = client.post("/predict/batch", json={"texts": ["love it", "awful, do not buy"]}).json()
        assert [p["label"] for p in batch["predictions"]] == ["positive", "negative"]

        assert client.post("/predict", json={"text": ""}).status_code == 422
        assert client.post("/predict", json={"text": "!!! ???"}).status_code == 422       # no words
        assert client.post("/predict", json={"text": "x" * 10001}).status_code == 422
        assert client.post("/predict/batch", json={"texts": []}).status_code == 422
        assert client.post("/predict/batch", json={"texts": ["ok"] * 101}).status_code == 422
        assert client.post("/predict", json={}).status_code == 422

        info = client.get("/model/info").json()
        assert info["metadata"]["model_version"] == pos["model_version"] and info["training"]["metrics"]["f1_macro"] > 0.88

        metrics = client.get("/metrics").text
        assert "sentiment_predictions_total" in metrics and "sentiment_request_latency_seconds_bucket" in metrics

    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(records) == 4 and all({"score", "n_tokens", "oov_rate", "model_version"} <= set(r) for r in records)
    assert all("text" not in r for r in records)  # raw text is not logged by default


def test_hot_reload_after_new_promotion(tmp_path):
    cfg = make_cfg(tmp_path)
    train(cfg)
    promote(cfg)
    with TestClient(create_app(cfg)) as client:
        v1 = client.get("/health").json()["model_version"]
        time.sleep(1.1)  # make sure the new metadata.json has a different mtime
        train(cfg)
        promote(cfg, force=True)
        v2 = client.get("/health").json()["model_version"]   # reload_check_seconds=0 in tests
        assert v1 != v2
        assert client.post("/predict", json={"text": "love it"}).json()["model_version"] == v2


def test_reload_endpoint_respects_admin_token(promoted_cfg, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    with TestClient(create_app(promoted_cfg)) as client:
        assert client.post("/model/reload").status_code == 401
        assert client.post("/model/reload", headers={"X-Admin-Token": "secret"}).status_code == 200
