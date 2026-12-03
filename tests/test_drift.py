
from sentiment_mlops.monitoring.drift import compute_drift_report, psi
from sentiment_mlops.simulate import simulate_traffic


def test_psi_zero_for_identical_and_large_for_shifted():
    same = [0.25, 0.25, 0.25, 0.25]
    assert psi(same, same) == 0.0
    assert psi(same, [0.7, 0.1, 0.1, 0.1]) > 0.2
    assert psi([0.5, 0.5, 0.0], [0.5, 0.5, 0.0]) == 0.0  # empty bins do not blow up


def test_no_model_and_insufficient_data(cfg):
    assert compute_drift_report(cfg, write=False)["status"] == "no_model"


def test_insufficient_data(promoted_cfg):
    from pathlib import Path
    Path(promoted_cfg["paths"]["predictions_log"]).unlink(missing_ok=True)
    simulate_traffic(promoted_cfg, n=20, domain="food", seed=3)
    report = compute_drift_report(promoted_cfg, write=False)
    assert report["status"] == "insufficient_data" and report["drift_detected"] is False


def test_same_distribution_is_not_flagged(promoted_cfg):
    from pathlib import Path
    Path(promoted_cfg["paths"]["predictions_log"]).unlink(missing_ok=True)
    for seed in (3, 4, 5):  # several samples so a single lucky seed cannot hide a flaky threshold
        Path(promoted_cfg["paths"]["predictions_log"]).unlink(missing_ok=True)
        simulate_traffic(promoted_cfg, n=500, domain="food", seed=seed)
        report = compute_drift_report(promoted_cfg, write=False)
        assert report["drift_detected"] is False, report["checks"]


def test_shifted_traffic_is_flagged_and_report_is_written(promoted_cfg):
    from pathlib import Path
    Path(promoted_cfg["paths"]["predictions_log"]).unlink(missing_ok=True)
    simulate_traffic(promoted_cfg, n=500, domain="electronics", seed=3)
    report = compute_drift_report(promoted_cfg)
    assert report["drift_detected"] is True
    assert {"length_psi", "oov_rate"} <= set(report["reasons"])
    assert (Path(promoted_cfg["paths"]["reports_dir"]) / "drift" / "latest.json").exists()


def test_only_records_of_the_live_model_version_are_used(promoted_cfg):
    import json
    from pathlib import Path
    log = Path(promoted_cfg["paths"]["predictions_log"])
    log.unlink(missing_ok=True)
    stale = {"ts": "x", "model_version": "old-model", "score": 0.5, "label": "positive", "n_chars": 10, "n_tokens": 2, "oov_rate": 0.0}
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("\n".join(json.dumps(stale) for _ in range(500)) + "\n{broken json\n")
    report = compute_drift_report(promoted_cfg, write=False)
    assert report["status"] == "insufficient_data" and report["n_samples"] == 0
