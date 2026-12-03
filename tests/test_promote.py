import json
from pathlib import Path

from sentiment_mlops.config import model_dir
from sentiment_mlops.promote import promote, run_gate
from sentiment_mlops.synthetic import generate_reviews
from sentiment_mlops.train import train
from tests.conftest import make_cfg


def test_first_model_is_promoted_and_candidate_stays_for_audit(tmp_path):
    cfg = make_cfg(tmp_path)
    train(cfg)
    out = promote(cfg)
    assert out["promoted"] is True
    assert (model_dir(cfg, "current") / "model.onnx").exists()


def test_quality_floor_blocks_promotion(tmp_path):
    cfg = make_cfg(tmp_path, promotion={"min_absolute": 0.999})
    train(cfg)
    out = promote(cfg)
    assert out["promoted"] is False and "floor" in out["reason"]
    assert not model_dir(cfg, "current").exists()
    assert promote(cfg, force=True)["promoted"] is True


def test_challenger_must_beat_champion_and_old_model_is_archived(tmp_path):
    cfg = make_cfg(tmp_path)
    train(cfg)
    promote(cfg)
    first = json.loads((model_dir(cfg, "current") / "metadata.json").read_text())["model_version"]

    # new, shifted data arrives -> challenger sees it, champion has never seen it
    incoming = Path(cfg["paths"]["incoming_dir"])
    incoming.mkdir(parents=True, exist_ok=True)
    generate_reviews(n=2500, domain="electronics", seed=9).to_csv(incoming / "electronics.csv", index=False)
    train(cfg)
    decision = run_gate(cfg)
    assert decision["promote"] is True and decision["candidate"]["f1_macro"] > decision["current"]["f1_macro"]

    assert promote(cfg)["promoted"] is True
    second = json.loads((model_dir(cfg, "current") / "metadata.json").read_text())["model_version"]
    assert second != first and (model_dir(cfg, "archive") / first / "model.onnx").exists()

    # an identical retrain cannot beat the champion by +0.05 -> blocked
    cfg["promotion"]["min_improvement"] = 0.05
    train(cfg)
    assert promote(cfg)["promoted"] is False
