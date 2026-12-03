"""Champion / challenger promotion gate.

The candidate (challenger) and the live model (champion) are both scored on the
candidate's holdout split, which contains the newest data. Comparing each model's
own test-set number would be unfair: the live model was evaluated on older data.

A candidate is promoted only if it clears an absolute quality floor and is at
least as good as the champion (plus `promotion.min_improvement`).
"""
from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import UTC, datetime

import pandas as pd

from .config import model_dir, path_from
from .metrics import compute_metrics
from .predictor import SentimentPredictor

log = logging.getLogger(__name__)


def run_gate(cfg: dict, write: bool = True) -> dict:
    p = cfg["promotion"]
    candidate_dir, current_dir = model_dir(cfg, "candidate"), model_dir(cfg, "current")
    if not (candidate_dir / "metadata.json").exists():
        raise FileNotFoundError("No candidate model. Run the train step first.")

    holdout = pd.read_csv(candidate_dir / "holdout.csv")
    texts, labels = holdout["text"].astype(str).tolist(), holdout["label"].to_numpy()
    candidate = SentimentPredictor(candidate_dir)
    cand_metrics = compute_metrics(labels, candidate.predict_scores(texts))

    decision: dict = {
        "decided_at": datetime.now(UTC).isoformat(),
        "metric": p["metric"],
        "holdout_rows": len(holdout),
        "candidate_version": candidate.version,
        "candidate": cand_metrics,
        "current_version": None,
        "current": None,
    }
    cand_value = cand_metrics[p["metric"]]

    if cand_value < p["min_absolute"]:
        decision.update(promote=False, reason=f"candidate {p['metric']}={cand_value:.4f} is below the floor {p['min_absolute']}")
    elif not (current_dir / "metadata.json").exists():
        decision.update(promote=True, reason="no model in production yet and candidate clears the quality floor")
    else:
        current = SentimentPredictor(current_dir)
        cur_metrics = compute_metrics(labels, current.predict_scores(texts))
        cur_value = cur_metrics[p["metric"]]
        decision.update(current_version=current.version, current=cur_metrics)
        if cand_value >= cur_value + p["min_improvement"]:
            decision.update(promote=True, reason=f"candidate {p['metric']} {cand_value:.4f} >= current {cur_value:.4f} + {p['min_improvement']}")
        else:
            decision.update(promote=False, reason=f"candidate {p['metric']} {cand_value:.4f} < current {cur_value:.4f} + {p['min_improvement']}")

    if write:
        out = path_from(cfg, "reports_dir")
        out.mkdir(parents=True, exist_ok=True)
        (out / "promotion_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    log.info("gate: promote=%s (%s)", decision["promote"], decision["reason"])
    return decision


def promote(cfg: dict, force: bool = False) -> dict:
    """Run the gate and, if it passes (or force=True), make the candidate the live model."""
    decision = run_gate(cfg)
    if not decision["promote"] and not force:
        return {**decision, "promoted": False}

    candidate_dir, current_dir, archive_dir = model_dir(cfg, "candidate"), model_dir(cfg, "current"), model_dir(cfg, "archive")
    staging = current_dir.with_name("current.staging")
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(candidate_dir, staging)

    if current_dir.exists():
        archive_dir.mkdir(parents=True, exist_ok=True)
        old_version = json.loads((current_dir / "metadata.json").read_text(encoding="utf-8"))["model_version"]
        target = archive_dir / old_version
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(current_dir), str(target))
    os.replace(staging, current_dir)  # the API sees the new metadata.json and hot-reloads

    meta = json.loads((current_dir / "metadata.json").read_text(encoding="utf-8"))
    alias_set = _set_mlflow_alias(cfg, meta)
    log.info("promoted %s (mlflow alias set: %s)", meta["model_version"], alias_set)
    return {**decision, "promoted": True, "forced": force and not decision["promote"], "mlflow_alias_set": alias_set}


def _set_mlflow_alias(cfg: dict, meta: dict) -> bool:
    m = cfg["mlflow"]
    if not m["enabled"] or not meta.get("mlflow_model_version"):
        return False
    try:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=m["tracking_uri"])
        client.set_registered_model_alias(m["registered_model_name"], m["champion_alias"], meta["mlflow_model_version"])
        return True
    except Exception as exc:  # the model is live either way; the registry is bookkeeping
        log.warning("could not set MLflow alias: %s", exc)
        return False
