"""Command line entry point.  python -m sentiment_mlops.cli --help"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import load_config, model_dir, path_from


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def cmd_generate_data(args, cfg):
    from .synthetic import generate_reviews

    out = Path(args.out) if args.out else path_from(cfg, "raw_data")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_reviews(n=args.n, domain=args.domain, seed=args.seed)
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} synthetic '{args.domain}' reviews to {out}")


def cmd_train(args, cfg):
    from .train import train

    result = train(cfg, use_mlflow=False if args.no_mlflow else None)
    _print(result)


def cmd_gate(args, cfg):
    from .promote import run_gate

    _print(run_gate(cfg))


def cmd_promote(args, cfg):
    from .promote import promote

    _print(promote(cfg, force=args.force))


def cmd_retrain(args, cfg):
    """train -> gate -> promote in one go (what the Airflow DAG does step by step)."""
    from .promote import promote
    from .train import train

    train(cfg, use_mlflow=False if args.no_mlflow else None)
    _print(promote(cfg, force=args.force))


def cmd_drift(args, cfg):
    from .monitoring.drift import compute_drift_report

    report = compute_drift_report(cfg)
    _print(report)
    if args.fail_on_drift and report["drift_detected"]:
        sys.exit(2)


def cmd_check_new_data(args, cfg):
    """Has the labelled dataset changed since the live model was trained?"""
    from .data import data_fingerprint, load_labeled_data

    current = model_dir(cfg, "current") / "metadata.json"
    try:
        fingerprint = data_fingerprint(load_labeled_data(cfg))
    except FileNotFoundError:
        fingerprint = None
    live_hash = json.loads(current.read_text(encoding="utf-8"))["data_hash"] if current.exists() else None
    result = {"new_data": bool(fingerprint and fingerprint != live_hash), "dataset_hash": fingerprint, "live_model_data_hash": live_hash}
    out = path_from(cfg, "reports_dir")
    out.mkdir(parents=True, exist_ok=True)
    (out / "new_data.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _print(result)


def cmd_simulate(args, cfg):
    from .simulate import simulate_traffic

    n = simulate_traffic(cfg, n=args.n, domain=args.domain, seed=args.seed, mode=args.mode, url=args.url)
    print(f"simulated {n} '{args.domain}' requests ({args.mode} mode)")


def cmd_serve(args, cfg):
    import uvicorn

    uvicorn.run("sentiment_mlops.serving.app:create_app", factory=True, host=args.host, port=args.port, reload=args.reload)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sentiment-mlops", description=__doc__)
    p.add_argument("--config", default=None, help="path to config yaml (default configs/config.yaml)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("generate-data", help="create synthetic demo reviews (csv)")
    s.add_argument("--n", type=int, default=6000)
    s.add_argument("--domain", choices=["food", "electronics"], default="food")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", default=None, help="default: paths.raw_data")
    s.set_defaults(fn=cmd_generate_data)

    s = sub.add_parser("train", help="train a candidate model (models/candidate)")
    s.add_argument("--no-mlflow", action="store_true")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("gate", help="compare candidate vs live model on the shared holdout")
    s.set_defaults(fn=cmd_gate)

    s = sub.add_parser("promote", help="promote the candidate if it passes the gate")
    s.add_argument("--force", action="store_true", help="skip the gate")
    s.set_defaults(fn=cmd_promote)

    s = sub.add_parser("retrain", help="train + gate + promote")
    s.add_argument("--no-mlflow", action="store_true")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_retrain)

    s = sub.add_parser("drift", help="compare recent traffic with the training reference")
    s.add_argument("--fail-on-drift", action="store_true", help="exit with code 2 when drift is detected")
    s.set_defaults(fn=cmd_drift)

    s = sub.add_parser("check-new-data", help="detect new labelled data since the live model was trained")
    s.set_defaults(fn=cmd_check_new_data)

    s = sub.add_parser("simulate", help="generate synthetic production traffic")
    s.add_argument("--n", type=int, default=600)
    s.add_argument("--domain", choices=["food", "electronics"], default="food")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--mode", choices=["local", "http"], default="local")
    s.add_argument("--url", default="http://localhost:8000")
    s.set_defaults(fn=cmd_simulate)

    s = sub.add_parser("serve", help="run the API with uvicorn")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")
    s.set_defaults(fn=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("alembic").setLevel(logging.WARNING)
    args.fn(args, load_config(args.config))


if __name__ == "__main__":
    main()
