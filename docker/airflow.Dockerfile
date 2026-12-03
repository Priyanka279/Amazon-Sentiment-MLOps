# Airflow with the ML dependencies isolated in their own virtualenv (/opt/mlenv),
# so Airflow's pinned dependency set never conflicts with scikit-learn/onnx/mlflow.
# (/opt/mlenv is deliberately outside /opt/airflow, which docker-compose bind-mounts.)
FROM apache/airflow:2.10.5-python3.12
USER root
RUN python -m venv /opt/mlenv && chown -R airflow:0 /opt/mlenv
USER airflow
COPY requirements.txt requirements-serve.txt /tmp/
RUN /opt/mlenv/bin/pip install --no-cache-dir -r /tmp/requirements.txt
ENV ML_PYTHON=/opt/mlenv/bin/python
