"""ONNX Runtime inference. Used by the API, the gate and the traffic simulator.

Deliberately has no scikit-learn dependency, so the serving image stays small.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .text import normalize_text, tokenize


@dataclass(frozen=True)
class Prediction:
    label: str            # "positive" | "negative"
    score: float          # probability of the positive class
    n_chars: int
    n_tokens: int
    oov_rate: float       # share of tokens the model vocabulary has never seen


class SentimentPredictor:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.metadata = json.loads((self.model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.version: str = self.metadata["model_version"]
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(self.model_dir / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input = self.session.get_inputs()[0].name
        self._prob_output = self.session.get_outputs()[1].name
        vocab_file = self.model_dir / "vocab_unigrams.txt"
        self.vocab = frozenset(vocab_file.read_text(encoding="utf-8").splitlines()) if vocab_file.exists() else frozenset()

    def predict_scores(self, texts: Sequence[str]) -> np.ndarray:
        """Positive-class probability for already-normalised texts."""
        batch = np.array([[t] for t in texts], dtype=object)
        probs = self.session.run([self._prob_output], {self._input: batch})[0]
        return np.asarray(probs, dtype=np.float64)[:, 1]

    def featurize(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_chars, n_tokens, oov = [], [], []
        for text in texts:
            tokens = tokenize(text)
            n_chars.append(len(text))
            n_tokens.append(len(tokens))
            unseen = sum(1 for tok in tokens if tok not in self.vocab)
            oov.append(unseen / len(tokens) if tokens else 0.0)
        return np.array(n_chars), np.array(n_tokens), np.array(oov)

    def predict(self, raw_texts: Sequence[str]) -> list[Prediction]:
        texts = [normalize_text(t) for t in raw_texts]
        scores = self.predict_scores(texts)
        n_chars, n_tokens, oov = self.featurize(texts)
        return [
            Prediction(
                label="positive" if s >= 0.5 else "negative",
                score=float(s),
                n_chars=int(c),
                n_tokens=int(t),
                oov_rate=float(o),
            )
            for s, c, t, o in zip(scores, n_chars, n_tokens, oov, strict=True)
        ]
