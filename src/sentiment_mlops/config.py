"""Configuration loading.

Everything lives in configs/config.yaml. A few environment variables override it
so the same code runs locally, in tests and in Docker:

  PROJECT_ROOT          project directory (default: current working directory)
  SENTIMENT_CONFIG      path to the yaml file (default: configs/config.yaml)
  MLFLOW_TRACKING_URI   overrides mlflow.tracking_uri
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = "configs/config.yaml"


def project_root() -> Path:
    return Path(os.environ.get("PROJECT_ROOT", Path.cwd())).resolve()


def _deep_update(base: dict, new: dict) -> dict:
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | os.PathLike | None = None, overrides: dict | None = None) -> dict[str, Any]:
    root = project_root()
    cfg_path = Path(path or os.environ.get("SENTIMENT_CONFIG", DEFAULT_CONFIG_PATH))
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    with open(cfg_path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if tracking_uri:
        cfg["mlflow"]["tracking_uri"] = tracking_uri
    if overrides:
        cfg = _deep_update(copy.deepcopy(cfg), overrides)
    cfg["_root"] = str(root)
    return cfg


def path_from(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def model_dir(cfg: dict, name: str) -> Path:
    """name is one of: candidate, current, archive."""
    return path_from(cfg, "models_dir") / name
