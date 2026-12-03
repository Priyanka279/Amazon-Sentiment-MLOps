"""Training: fit, evaluate, export to ONNX, verify parity, log to MLflow.

Output goes to models/candidate/. Nothing reaches production until the
promotion gate (promote.py) approves it.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import model_dir
from .data import data_fingerprint, load_labeled_data, split_data
from .metrics import compute_metrics
from .monitoring.drift import build_reference_stats
from .predictor import SentimentPredictor

log = logging.getLogger(__name__)

PARITY_TOLERANCE = 1e-4


def build_pipeline(cfg: dict) -> Pipeline:
    t, lr = cfg["model"]["tfidf"], cfg["model"]["logreg"]
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=False,  # text is already lowercased by normalize_text (see text.py)
            max_features=t["max_features"],
            ngram_range=tuple(t["ngram_range"]),
            min_df=t["min_df"],
            sublinear_tf=t["sublinear_tf"],
        )),
        ("clf", LogisticRegression(C=lr["C"], max_iter=lr["max_iter"], class_weight=lr["class_weight"])),
    ])


def export_onnx(pipeline: Pipeline, path: Path) -> None:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import StringTensorType

    clf = pipeline.named_steps["clf"]
    onnx_model = convert_sklearn(
        pipeline,
        initial_types=[("input", StringTensorType([None, 1]))],
        options={id(clf): {"zipmap": False}},
        target_opset={"": 17, "ai.onnx.ml": 3},
    )
    path.write_bytes(onnx_model.SerializeToString())


def _git_sha() -> str:
    if os.environ.get("GIT_SHA"):
        return os.environ["GIT_SHA"]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def _latency_ms(fn, texts: list[str], n: int = 200) -> dict:
    timings = []
    for text in texts[:n]:
        start = time.perf_counter()
        fn(text)
        timings.append((time.perf_counter() - start) * 1000)
    return {"p50": float(np.percentile(timings, 50)), "p95": float(np.percentile(timings, 95))}


def _flatten(prefix: str, value, out: dict) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else k, v, out)
    else:
        out[prefix] = value


def log_to_mlflow(cfg: dict, candidate: Path, pipeline: Pipeline, metadata: dict, metrics: dict, extra: dict) -> tuple[str, str | None]:
    import mlflow

    m = cfg["mlflow"]
    mlflow.set_tracking_uri(m["tracking_uri"])
    mlflow.set_experiment(m["experiment_name"])
    params: dict = {}
    _flatten("", {"model": cfg["model"], "data": {k: cfg["data"][k] for k in ("positive_min_rating", "negative_max_rating", "test_size", "max_rows")}}, params)
    with mlflow.start_run(run_name=metadata["model_version"]) as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.set_tags({"model_version": metadata["model_version"], "data_hash": metadata["data_hash"], "git_sha": metadata["git_sha"]})
        mlflow.log_metrics({k: v for k, v in {**metrics, **extra}.items() if isinstance(v, (int, float)) and np.isfinite(v)})
        mlflow.log_artifacts(str(candidate), artifact_path="candidate")  # onnx, joblib, reference stats, metrics
        info = mlflow.sklearn.log_model(pipeline, name="sklearn_pipeline", registered_model_name=m["registered_model_name"])
        return run.info.run_id, getattr(info, "registered_model_version", None)


def train(cfg: dict, use_mlflow: bool | None = None) -> dict:
    use_mlflow = cfg["mlflow"]["enabled"] if use_mlflow is None else use_mlflow

    everything = load_labeled_data(cfg, keep_neutral=True)
    df = everything[everything["label"] >= 0].reset_index(drop=True)
    neutral = everything[everything["label"] < 0]
    if df["label"].nunique() < 2:
        raise ValueError("Training data contains only one class.")
    train_df, test_df = split_data(df, cfg)
    log.info("train=%d test=%d positive_rate=%.3f", len(train_df), len(test_df), df["label"].mean())

    pipeline = build_pipeline(cfg)
    started = time.perf_counter()
    pipeline.fit(train_df["text"], train_df["label"])
    train_seconds = time.perf_counter() - started
    sk_scores = pipeline.predict_proba(test_df["text"])[:, 1]

    candidate = model_dir(cfg, "candidate")
    if candidate.exists():
        shutil.rmtree(candidate)
    candidate.mkdir(parents=True)

    data_hash = data_fingerprint(df)
    version = f"{datetime.now(UTC):%Y%m%d%H%M%S}-{data_hash[:7]}"
    vectorizer = pipeline.named_steps["tfidf"]
    (candidate / "vocab_unigrams.txt").write_text("\n".join(t for t in vectorizer.vocabulary_ if " " not in t), encoding="utf-8")
    joblib.dump(pipeline, candidate / "model.joblib")
    export_onnx(pipeline, candidate / "model.onnx")

    import onnx  # noqa: E401  (versions recorded in metadata)
    import onnxruntime
    import sklearn
    metadata = {
        "model_version": version,
        "trained_at": datetime.now(UTC).isoformat(),
        "data_hash": data_hash,
        "n_rows": int(len(df)), "n_train": int(len(train_df)), "n_test": int(len(test_df)),
        "data_sources": sorted(df["source"].unique().tolist()),
        "git_sha": _git_sha(),
        "libraries": {"scikit-learn": sklearn.__version__, "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__},
        "mlflow_run_id": None, "mlflow_model_version": None,
    }
    (candidate / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # --- verify the ONNX model behaves like the sklearn model -------------------------------------------------
    predictor = SentimentPredictor(candidate)
    onnx_scores = predictor.predict_scores(test_df["text"].tolist())
    parity = float(np.max(np.abs(onnx_scores - sk_scores)))
    if parity > PARITY_TOLERANCE:
        raise RuntimeError(f"ONNX output differs from sklearn by {parity:.2e} (tolerance {PARITY_TOLERANCE}); refusing to continue.")

    metrics = compute_metrics(test_df["label"], onnx_scores)
    # Reference for drift = a held-out slice that looks like live traffic: the labelled test split plus a
    # proportional share of neutral (3-star) reviews, which are never trained on but do show up in production.
    neutral_ref = neutral.sample(frac=cfg["data"]["test_size"], random_state=cfg["data"]["random_state"]) if len(neutral) else neutral
    ref_texts = test_df["text"].tolist() + neutral_ref["text"].tolist()
    ref_scores = predictor.predict_scores(ref_texts)
    _, ref_tokens, ref_oov = predictor.featurize(ref_texts)
    reference = build_reference_stats(ref_scores, ref_tokens, ref_oov, seed=cfg["data"]["random_state"])
    (candidate / "reference_stats.json").write_text(json.dumps(reference), encoding="utf-8")

    sample = test_df["text"].tolist()
    onnx_lat = _latency_ms(lambda t: predictor.predict_scores([t]), sample)
    sk_lat = _latency_ms(lambda t: pipeline.predict_proba([t]), sample)
    extra = {
        "onnx_max_abs_diff": parity, "train_seconds": train_seconds,
        "latency_ms_p50_onnx": onnx_lat["p50"], "latency_ms_p95_onnx": onnx_lat["p95"],
        "latency_ms_p50_sklearn": sk_lat["p50"], "latency_ms_p95_sklearn": sk_lat["p95"],
    }

    holdout = test_df.sample(n=min(len(test_df), cfg["data"]["holdout_max_rows"]), random_state=cfg["data"]["random_state"])
    holdout[["text", "label"]].to_csv(candidate / "holdout.csv", index=False)
    (candidate / "metrics.json").write_text(json.dumps({"metrics": metrics, **extra}, indent=2), encoding="utf-8")

    if use_mlflow:
        run_id, registered = log_to_mlflow(cfg, candidate, pipeline, metadata, metrics, extra)
        metadata["mlflow_run_id"], metadata["mlflow_model_version"] = run_id, registered
        (candidate / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        log.info("logged MLflow run %s (registered version %s)", run_id, registered)

    log.info("candidate %s: f1_macro=%.4f accuracy=%.4f auc=%.4f", version, metrics["f1_macro"], metrics["accuracy"], metrics["roc_auc"])
    return {"model_version": version, "metrics": metrics, **extra, "mlflow_run_id": metadata["mlflow_run_id"]}
