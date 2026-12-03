# syntax=docker/dockerfile:1
# Two targets from one file:
#   serve  - small image for the prediction API (onnxruntime + fastapi only)
#   train  - full toolchain (scikit-learn, skl2onnx, mlflow ...); also runs the MLflow server
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app/src PROJECT_ROOT=/app
WORKDIR /app

FROM base AS serve
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt
COPY src ./src
COPY configs ./configs
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"
CMD ["uvicorn", "sentiment_mlops.serving.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS train
COPY requirements.txt requirements-serve.txt ./
RUN pip install -r requirements.txt
COPY src ./src
COPY configs ./configs
CMD ["python", "-m", "sentiment_mlops.cli", "--help"]
