import json

import joblib
import numpy as np

from sentiment_mlops.config import model_dir
from sentiment_mlops.predictor import SentimentPredictor
from sentiment_mlops.text import normalize_text
from sentiment_mlops.train import train


def test_train_writes_all_artifacts_and_is_accurate(cfg):
    result = train(cfg)
    cand = model_dir(cfg, "candidate")
    for name in ["model.onnx", "model.joblib", "metadata.json", "metrics.json", "reference_stats.json", "holdout.csv", "vocab_unigrams.txt"]:
        assert (cand / name).exists(), name
    assert result["metrics"]["f1_macro"] > 0.88
    assert result["onnx_max_abs_diff"] < 1e-4


def test_onnx_matches_sklearn_on_awkward_text(cfg):
    train(cfg)
    cand = model_dir(cfg, "candidate")
    pipe, predictor = joblib.load(cand / "model.joblib"), SentimentPredictor(cand)
    raw = ["I LOVE it!!! <br>Best coffee ever, a+", "Café was terrible… waste of $$$", "x", "it is okay i guess, nothing special",
           "great " * 300, "日本語 only text but great"]
    texts = [normalize_text(t) for t in raw if normalize_text(t)]
    assert np.max(np.abs(pipe.predict_proba(texts)[:, 1] - predictor.predict_scores(texts))) < 1e-4


def test_metadata_records_provenance(cfg):
    train(cfg)
    meta = json.loads((model_dir(cfg, "candidate") / "metadata.json").read_text())
    assert meta["data_hash"] and meta["model_version"].endswith(meta["data_hash"][:7])
    assert {"scikit-learn", "onnx", "onnxruntime"} <= set(meta["libraries"])


def test_mlflow_run_and_registry(tmp_path):
    from mlflow import MlflowClient

    from sentiment_mlops.promote import promote
    from tests.conftest import make_cfg

    cfg = make_cfg(tmp_path, use_mlflow=True)
    result = train(cfg)
    assert result["mlflow_run_id"]
    out = promote(cfg)
    assert out["promoted"] and out["mlflow_alias_set"]
    client = MlflowClient(tracking_uri=cfg["mlflow"]["tracking_uri"])
    mv = client.get_model_version_by_alias(cfg["mlflow"]["registered_model_name"], cfg["mlflow"]["champion_alias"])
    assert mv.run_id == result["mlflow_run_id"]
    run = client.get_run(result["mlflow_run_id"])
    assert run.data.metrics["f1_macro"] > 0.88 and "model.tfidf.ngram_range" in run.data.params
