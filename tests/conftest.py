import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ["PROJECT_ROOT"] = str(ROOT)

from sentiment_mlops.config import load_config  # noqa: E402
from sentiment_mlops.synthetic import generate_reviews  # noqa: E402


def make_cfg(base: Path, n: int = 2500, use_mlflow: bool = False, **overrides) -> dict:
    """An isolated config: every path lives under `base`, so tests never touch the real project dirs."""
    (base / "data" / "raw").mkdir(parents=True, exist_ok=True)
    generate_reviews(n=n, domain="food", seed=1).to_csv(base / "data" / "raw" / "reviews.csv", index=False)
    cfg = {
        "paths": {
            "raw_data": str(base / "data/raw/reviews.csv"),
            "incoming_dir": str(base / "data/incoming"),
            "models_dir": str(base / "models"),
            "predictions_log": str(base / "data/predictions/predictions.jsonl"),
            "reports_dir": str(base / "reports"),
        },
        "mlflow": {"enabled": use_mlflow, "tracking_uri": f"sqlite:///{base / 'mlflow.db'}"},
        "model": {"tfidf": {"max_features": 5000, "min_df": 2}},
        "drift": {"min_samples": 150},
        "serving": {"reload_check_seconds": 0},
    }
    for key, value in overrides.items():
        cfg.setdefault(key, {}).update(value)
    return load_config(overrides=cfg)


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


@pytest.fixture(scope="module")
def promoted_cfg(tmp_path_factory):
    """A project with a trained and promoted model, shared by tests in one module (training takes ~1s)."""
    from sentiment_mlops.promote import promote
    from sentiment_mlops.train import train

    base = tmp_path_factory.mktemp("project")
    cfg = make_cfg(base)
    train(cfg)
    promote(cfg)
    return cfg
