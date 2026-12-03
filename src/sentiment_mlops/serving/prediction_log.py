"""Append-only JSONL log of every prediction (the input to drift monitoring)."""
from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path

from ..predictor import Prediction

log = logging.getLogger(__name__)


class PredictionLogger:
    def __init__(self, path: Path, enabled: bool = True, log_text: bool = False):
        self.path, self.enabled, self.log_text = Path(path), enabled, log_text
        self._lock = threading.Lock()
        if enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, model_version: str, predictions: list[Prediction], texts: list[str] | None = None) -> None:
        if not self.enabled:
            return
        ts = datetime.now(UTC).isoformat()
        lines = []
        for i, pred in enumerate(predictions):
            rec = {"ts": ts, "model_version": model_version, "score": round(pred.score, 6), "label": pred.label,
                   "n_chars": pred.n_chars, "n_tokens": pred.n_tokens, "oov_rate": round(pred.oov_rate, 6)}
            if self.log_text and texts is not None:
                rec["text"] = texts[i]
            lines.append(json.dumps(rec))
        try:
            with self._lock, open(self.path, "a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
        except OSError as exc:  # never fail a prediction because logging failed
            log.warning("could not write prediction log: %s", exc)
