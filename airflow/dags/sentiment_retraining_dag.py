"""Weekly retraining pipeline for the sentiment model.

    check_drift ─┐
                 ├─> decide_retrain ─┬─> train_candidate -> evaluate_gate -> decide_promote ─┬─> promote_candidate ─┐
    check_new_data ┘                 │                                                      └─> keep_current ──────┤
                                     └─> skip_retrain ───────────────────────────────────────────────────────────────┴─> done

Retraining happens when drift is detected, when new labelled data has arrived
since the live model was trained, or when the run is triggered with
{"force_retrain": true}. A trained candidate only goes live if it passes the
champion/challenger gate (see src/sentiment_mlops/promote.py).

All ML work happens in a separate virtualenv (ML_PYTHON), so Airflow's own
dependency set never has to agree with scikit-learn / onnx / mlflow versions.
The Python callables here only read small JSON files and pick a branch.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator

ROOT = Path(os.environ.get("PROJECT_ROOT", "/app"))
ML_PYTHON = os.environ.get("ML_PYTHON", "python")
CLI = f"cd {ROOT} && {ML_PYTHON} -m sentiment_mlops.cli"
TASK_ENV = {
    "PROJECT_ROOT": str(ROOT),
    "PYTHONPATH": str(ROOT / "src"),
    "MLFLOW_TRACKING_URI": os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
}


def _read_json(relative: str) -> dict:
    path = ROOT / relative
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _decide_retrain(**context) -> str:
    drift = _read_json("reports/drift/latest.json")
    new_data = _read_json("reports/new_data.json")
    forced = bool(context["params"].get("force_retrain"))
    if forced or drift.get("drift_detected") or new_data.get("new_data"):
        return "train_candidate"
    return "skip_retrain"


def _decide_promote(**_) -> str:
    decision = _read_json("reports/promotion_decision.json")
    return "promote_candidate" if decision.get("promote") else "keep_current"


with DAG(
    dag_id="sentiment_retraining",
    description="Drift check, retrain, champion/challenger gate, promotion",
    schedule="@weekly",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    params={"force_retrain": False},
    default_args={"owner": "ml-platform", "retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["mlops", "sentiment"],
) as dag:
    check_drift = BashOperator(task_id="check_drift", bash_command=f"{CLI} drift", env=TASK_ENV, append_env=True)
    check_new_data = BashOperator(task_id="check_new_data", bash_command=f"{CLI} check-new-data", env=TASK_ENV, append_env=True)
    decide_retrain = BranchPythonOperator(task_id="decide_retrain", python_callable=_decide_retrain)

    train_candidate = BashOperator(task_id="train_candidate", bash_command=f"{CLI} train", env=TASK_ENV, append_env=True)
    evaluate_gate = BashOperator(task_id="evaluate_gate", bash_command=f"{CLI} gate", env=TASK_ENV, append_env=True)
    decide_promote = BranchPythonOperator(task_id="decide_promote", python_callable=_decide_promote)
    promote_candidate = BashOperator(task_id="promote_candidate", bash_command=f"{CLI} promote", env=TASK_ENV, append_env=True)

    keep_current = EmptyOperator(task_id="keep_current")
    skip_retrain = EmptyOperator(task_id="skip_retrain")
    done = EmptyOperator(task_id="done", trigger_rule="none_failed_min_one_success")

    [check_drift, check_new_data] >> decide_retrain
    decide_retrain >> [train_candidate, skip_retrain]
    train_candidate >> evaluate_gate >> decide_promote >> [promote_candidate, keep_current]
    [promote_candidate, keep_current, skip_retrain] >> done
