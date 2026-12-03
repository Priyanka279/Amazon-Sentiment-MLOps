"""Drift monitoring.

At training time we store reference statistics of the validation set (score
histogram, review-length bins, out-of-vocabulary rate, positive rate). At serving
time every prediction is logged with the same features. The drift job compares
the recent window of live traffic against that reference:

  * PSI on the predicted-score distribution   (output drift)
  * PSI on review length in tokens            (input drift)
  * 2-sample KS test on token counts          (input drift, needs effect size too)
  * shift in the out-of-vocabulary token rate (new words the model never saw)
  * shift in the share of positive predictions

Labels are not available in production, so this is *unsupervised* drift
detection: it says "the traffic looks different", not "accuracy dropped".
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy import stats

from ..config import model_dir, path_from

SCORE_EDGES = np.linspace(0.0, 1.0, 11)


def psi(reference_props, current_props, eps: float = 1e-4) -> float:
    """Population Stability Index between two binned distributions."""
    ref = np.clip(np.asarray(reference_props, dtype=float), eps, None)
    cur = np.clip(np.asarray(current_props, dtype=float), eps, None)
    ref, cur = ref / ref.sum(), cur / cur.sum()
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _score_props(scores: np.ndarray) -> list[float]:
    counts, _ = np.histogram(np.clip(scores, 0.0, 1.0), bins=SCORE_EDGES)
    return (counts / max(counts.sum(), 1)).tolist()


def _length_props(n_tokens: np.ndarray, inner_edges: list[float]) -> list[float]:
    idx = np.searchsorted(np.asarray(inner_edges), n_tokens, side="right")
    counts = np.bincount(idx, minlength=len(inner_edges) + 1)
    return (counts / max(counts.sum(), 1)).tolist()


def build_reference_stats(scores: np.ndarray, n_tokens: np.ndarray, oov_rates: np.ndarray, seed: int = 0) -> dict:
    inner = sorted({float(q) for q in np.quantile(n_tokens, np.linspace(0.1, 0.9, 9))})
    rng = np.random.default_rng(seed)
    sample = n_tokens if len(n_tokens) <= 2000 else rng.choice(n_tokens, size=2000, replace=False)
    return {
        "n": int(len(scores)),
        "score_props": _score_props(scores),
        "length_inner_edges": inner,
        "length_props": _length_props(n_tokens, inner),
        "n_tokens_sample": [int(x) for x in sample],
        "oov_rate_mean": float(np.mean(oov_rates)),
        "positive_rate": float(np.mean(scores >= 0.5)),
        "created_at": datetime.now(UTC).isoformat(),
    }


def read_prediction_log(path: Path, model_version: str, max_records: int) -> list[dict]:
    if not path.exists():
        return []
    records: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # a half-written last line must not break the job
            if rec.get("model_version") == model_version:
                records.append(rec)
    return records[-max_records:]


def compute_drift_report(cfg: dict, write: bool = True) -> dict:
    d = cfg["drift"]
    current_dir = model_dir(cfg, "current")
    report: dict = {"generated_at": datetime.now(UTC).isoformat(), "drift_detected": False, "checks": {}, "reasons": []}

    if not (current_dir / "metadata.json").exists():
        report.update(status="no_model", message="No promoted model found in models/current.")
        return _finish(cfg, report, write)

    meta = json.loads((current_dir / "metadata.json").read_text(encoding="utf-8"))
    ref = json.loads((current_dir / "reference_stats.json").read_text(encoding="utf-8"))
    report["model_version"] = meta["model_version"]

    records = read_prediction_log(path_from(cfg, "predictions_log"), meta["model_version"], d["window_size"])
    report["n_samples"] = len(records)
    if len(records) < d["min_samples"]:
        report.update(status="insufficient_data",
                      message=f"{len(records)} logged predictions for this model, need {d['min_samples']}.")
        return _finish(cfg, report, write)

    scores = np.array([r["score"] for r in records], dtype=float)
    n_tokens = np.array([r["n_tokens"] for r in records], dtype=float)
    oov = np.array([r["oov_rate"] for r in records], dtype=float)

    checks = report["checks"]
    score_psi = psi(ref["score_props"], _score_props(scores))
    checks["score_psi"] = {"value": score_psi, "threshold": d["psi_threshold"], "drifted": score_psi > d["psi_threshold"]}

    length_psi = psi(ref["length_props"], _length_props(n_tokens, ref["length_inner_edges"]))
    checks["length_psi"] = {"value": length_psi, "threshold": d["psi_threshold"], "drifted": length_psi > d["psi_threshold"]}

    ks = stats.ks_2samp(np.asarray(ref["n_tokens_sample"], dtype=float), n_tokens)
    ks_drift = bool(ks.pvalue < d["ks_pvalue_threshold"] and ks.statistic > d["ks_stat_threshold"])
    checks["token_count_ks"] = {"statistic": float(ks.statistic), "pvalue": float(ks.pvalue), "drifted": ks_drift}

    oov_delta = float(np.mean(oov) - ref["oov_rate_mean"])
    checks["oov_rate"] = {"reference": ref["oov_rate_mean"], "current": float(np.mean(oov)), "delta": oov_delta,
                          "threshold": d["oov_abs_increase"], "drifted": oov_delta > d["oov_abs_increase"]}

    pos_rate = float(np.mean(scores >= 0.5))
    pos_delta = pos_rate - ref["positive_rate"]
    checks["positive_rate"] = {"reference": ref["positive_rate"], "current": pos_rate, "delta": pos_delta,
                               "threshold": d["positive_rate_abs_shift"], "drifted": abs(pos_delta) > d["positive_rate_abs_shift"]}

    report["reasons"] = [name for name, c in checks.items() if c["drifted"]]
    report["drift_detected"] = bool(report["reasons"])
    report["status"] = "drift_detected" if report["drift_detected"] else "ok"
    return _finish(cfg, report, write)


def _finish(cfg: dict, report: dict, write: bool) -> dict:
    if write:
        out_dir = path_from(cfg, "reports_dir") / "drift"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        text = json.dumps(report, indent=2)
        (out_dir / f"drift_{stamp}.json").write_text(text, encoding="utf-8")
        (out_dir / "latest.json").write_text(text, encoding="utf-8")
    return report
