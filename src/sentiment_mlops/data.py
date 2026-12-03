"""Loading and labelling review data.

Works with the usual Amazon review dumps: a text column and a 1-5 star rating
column, in csv or json-lines (optionally gzipped). Column names are detected from
a list of common aliases, or set explicitly in configs/config.yaml.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import path_from
from .text import normalize_text

log = logging.getLogger(__name__)

ALIASES = {
    "text": ["text", "reviewText", "review_text", "Text", "review_body", "content", "review", "body"],
    "rating": ["rating", "overall", "Score", "score", "star_rating", "stars", "star_rating_value"],
}
CSV_SUFFIXES = (".csv", ".csv.gz")
JSONL_SUFFIXES = (".jsonl", ".jsonl.gz", ".json", ".json.gz")


def _read_any(path: Path) -> pd.DataFrame:
    name = path.name.lower()
    if name.endswith(CSV_SUFFIXES):
        return pd.read_csv(path)
    if name.endswith(JSONL_SUFFIXES):
        return pd.read_json(path, lines=True)
    raise ValueError(f"unsupported file type: {path.name}")


def _pick(df: pd.DataFrame, candidates: list[str], what: str, source: str) -> str:
    for name in candidates:
        if name in df.columns:
            return name
    raise KeyError(f"{source}: could not find the {what} column. Looked for {candidates}; "
                   f"columns present: {list(df.columns)[:15]}. Set data.{what}_column in configs/config.yaml.")


def list_data_files(cfg: dict) -> list[Path]:
    files: list[Path] = []
    raw = path_from(cfg, "raw_data")
    if raw.exists():
        files.append(raw)
    incoming = path_from(cfg, "incoming_dir")
    if incoming.exists():
        files.extend(sorted(p for p in incoming.iterdir() if p.name.lower().endswith(CSV_SUFFIXES + JSONL_SUFFIXES)))
    return files


def load_labeled_data(cfg: dict, keep_neutral: bool = False) -> pd.DataFrame:
    """Return DataFrame[text, label, source]; label 1 = positive, 0 = negative.

    With keep_neutral=True the 3-star reviews are kept with label -1. They are never
    used for training, but live traffic contains them, so the drift reference must too.
    """
    d = cfg["data"]
    files = list_data_files(cfg)
    if not files:
        raise FileNotFoundError(
            f"No data found. Expected {path_from(cfg, 'raw_data')} (or files in {path_from(cfg, 'incoming_dir')}). "
            "Put the Amazon reviews file there, or create demo data with: python -m sentiment_mlops.cli generate-data"
        )
    frames = []
    for path in files:
        raw = _read_any(path)
        text_col = _pick(raw, [d["text_column"]] + ALIASES["text"], "text", path.name)
        rating_col = _pick(raw, [d["rating_column"]] + ALIASES["rating"], "rating", path.name)
        frames.append(pd.DataFrame({
            "text": raw[text_col],
            "rating": pd.to_numeric(raw[rating_col], errors="coerce"),
            "source": path.name,
        }))
    df = pd.concat(frames, ignore_index=True).dropna(subset=["text", "rating"])
    df = df.assign(text=df["text"].map(normalize_text))
    df = df[df["text"].str.len() >= d["min_text_chars"]]
    label = np.where(df["rating"] >= d["positive_min_rating"], 1,
                     np.where(df["rating"] <= d["negative_max_rating"], 0, -1))
    df = df.assign(label=label)
    if not keep_neutral:
        df = df[df["label"] >= 0]
    df = df.drop_duplicates(subset="text")
    if d.get("max_rows") and len(df) > d["max_rows"]:
        df = df.sample(n=d["max_rows"], random_state=d["random_state"])
    df = df.reset_index(drop=True)
    log.info("loaded %d labelled reviews from %d file(s)", len(df), len(files))
    return df[["text", "label", "source"]]


def split_data(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = cfg["data"]
    return train_test_split(df, test_size=d["test_size"], random_state=d["random_state"], stratify=df["label"])


def data_fingerprint(df: pd.DataFrame) -> str:
    """Stable hash of the labelled dataset (text + label), used to detect new data."""
    hashed = pd.util.hash_pandas_object(df[["text", "label"]], index=False).to_numpy().tobytes()
    return hashlib.sha256(hashed).hexdigest()
