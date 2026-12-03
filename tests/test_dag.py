import ast
from pathlib import Path

DAG_FILE = Path(__file__).resolve().parents[1] / "airflow" / "dags" / "sentiment_retraining_dag.py"


def test_dag_file_is_valid_python_and_declares_expected_tasks():
    source = DAG_FILE.read_text(encoding="utf-8")  # Airflow itself is not installed in the test env
    tree = ast.parse(source)
    assert any(isinstance(n, ast.With) for n in ast.walk(tree))
    for task_id in ["check_drift", "check_new_data", "decide_retrain", "train_candidate", "evaluate_gate", "decide_promote", "promote_candidate"]:
        assert f'task_id="{task_id}"' in source, task_id
    assert 'dag_id="sentiment_retraining"' in source