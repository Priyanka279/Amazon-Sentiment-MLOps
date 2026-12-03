# Amazon Review Sentiment — MLOps Pipeline

A production-style ML system around a simple model: **train → export to ONNX → serve with FastAPI → track with MLflow → monitor drift → retrain on a schedule with Airflow → promote only if the new model wins.**

The model itself (TF-IDF + logistic regression) is intentionally boring. The point of the project is everything around it.

```mermaid
flowchart LR
    D[(Reviews CSV<br/>+ new labelled batches)] --> T[train.py<br/>TF-IDF + LogReg]
    T --> X[ONNX export<br/>+ parity check]
    T --> M[(MLflow<br/>runs, metrics,<br/>model registry)]
    X --> C[models/candidate]
    C --> G{Champion vs challenger<br/>on shared holdout}
    G -- wins --> P[models/current<br/>+ MLflow alias 'champion']
    G -- loses --> K[keep current]
    P --> A[FastAPI + ONNX Runtime<br/>/predict /metrics]
    A -- hot reload --> P
    A --> L[(prediction log<br/>jsonl)]
    L --> R[drift.py<br/>PSI, KS, OOV rate]
    R --> W[Airflow DAG<br/>weekly]
    D -. new data .-> W
    W --> T
```

## What is in here

| Area | What it does | Where |
|---|---|---|
| Training | TF-IDF (1-2 grams) + logistic regression, stratified split, full metrics | `src/sentiment_mlops/train.py` |
| ONNX export | skl2onnx, with a **parity check** that aborts if ONNX and sklearn disagree | `train.py` |
| Serving | FastAPI, ONNX Runtime, batch endpoint, validation, Prometheus metrics, hot reload | `serving/app.py` |
| Experiment tracking | MLflow params, metrics, artifacts, model registry, `champion` alias | `train.py`, `promote.py` |
| Promotion gate | Challenger vs champion scored on the **same** holdout; quality floor; archive + rollback copy | `promote.py` |
| Drift monitoring | PSI on scores and length, KS test, out-of-vocabulary rate, positive rate | `monitoring/drift.py` |
| Orchestration | Airflow DAG: drift check, new-data check, branch, train, gate, branch, promote | `airflow/dags/` |
| Packaging | Two Docker targets (small serving image, full training image), compose file | `Dockerfile`, `docker-compose.yml` |
| Quality | 28 tests, ruff, GitHub Actions CI | `tests/`, `.github/workflows/ci.yml` |

## Quickstart (local, ~2 minutes)

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.12 recommended (3.11+ works)
make install                                          # pip install -r requirements-dev.txt
make demo                                             # synthetic data -> train -> promote
make serve                                            # API on http://localhost:8000  (Swagger UI at /docs)
```

Windows without `make`: run the commands from the Makefile directly, e.g. `set PYTHONPATH=src` then `python -m sentiment_mlops.cli train`.

Try it:

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
     -d '{"text": "Great coffee, arrived fast and tastes fresh!"}'

curl -X POST localhost:8000/predict/batch -H 'content-type: application/json' \
     -d '{"texts": ["love it", "broke after a week, do not buy"]}'
```

MLflow UI for the local run: `mlflow ui --backend-store-uri sqlite:///mlflow.db` → http://localhost:5000

## Use the real Amazon reviews

`data/raw/reviews.csv` shipped here is **synthetic** so everything runs out of the box. For real results:

1. Download an Amazon reviews dataset (Kaggle "Amazon Fine Food Reviews", the UCSD Amazon reviews, or any export with review text + 1-5 stars).
2. Save it as `data/raw/reviews.csv` (csv/jsonl, optionally gzipped). Column names are auto-detected (`Text`/`Score`, `reviewText`/`overall`, `review_body`/`star_rating` ...); otherwise set `data.text_column` / `data.rating_column` in `configs/config.yaml`.
3. For big files set `data.max_rows` (e.g. 200000) to subsample.
4. `make train promote`. Everything downstream (ONNX, drift reference, gate) rebuilds itself.

4-5 stars → positive, 1-2 stars → negative. 3-star reviews are **not trained on**, but they are used when building the drift reference, because live traffic contains them (see "Lessons" below).

## The retraining loop, step by step

```bash
make demo                      # 1. v1 is live
make simulate-normal           # 2. 600 normal requests logged  -> make drift  => status: ok
make simulate-drift            # 3. 600 requests from a different product category
make drift                     #    => drift_detected: score_psi, length_psi, token_count_ks, oov_rate
python -m sentiment_mlops.cli generate-data --n 3000 --domain electronics --out data/incoming/electronics_batch1.csv
make retrain                   # 4. train v2 on old + new data, gate, promote
```

The gate decides using the numbers in `reports/promotion_decision.json`. With the synthetic data in this repo, the live model scored **0.867 macro-F1** on the shared holdout (which contains the new category) and the retrained candidate scored **0.943**, so it was promoted. The previous model is kept in `models/archive/<version>/`, and the running API switches to the new model within `serving.reload_check_seconds` without a restart.

### Drift checks (`configs/config.yaml → drift`)

| Check | Detects | Flag when |
|---|---|---|
| `score_psi` | output distribution moved | PSI > 0.2 |
| `length_psi` | review-length distribution moved | PSI > 0.2 |
| `token_count_ks` | same, via KS test | p < 0.01 **and** statistic > 0.10 |
| `oov_rate` | many words the model never saw | mean OOV up by > 0.05 |
| `positive_rate` | share of positive predictions moved | shift > 0.15 |

Labels do not exist in production, so this is **unsupervised** drift detection: it says "traffic looks different from training", not "accuracy fell". That is why the DAG also retrains whenever new labelled data lands, and why the gate measures real accuracy on a fresh holdout.

## Airflow

`airflow/dags/sentiment_retraining_dag.py` runs weekly (`@weekly`), or on demand with `{"force_retrain": true}`.

```
check_drift ─┐
             ├─> decide_retrain ─┬─> train_candidate -> evaluate_gate -> decide_promote ─┬─> promote_candidate ─┐
check_new_data ┘                 │                                                      └─> keep_current ──────┼─> done
                                 └─> skip_retrain ────────────────────────────────────────────────────────────┘
```

ML work runs in a separate virtualenv (`ML_PYTHON`) so Airflow's pinned dependencies never conflict with scikit-learn/onnx/mlflow.

## Docker

```bash
cp .env.example .env                       # then put the output of `id -u` / `id -g` in HOST_UID / HOST_GID
docker compose up --build -d               # api :8000, mlflow :5000, airflow :8080
docker compose --profile tools run --rm trainer generate-data    # or copy your real reviews.csv into data/raw/
docker compose --profile tools run --rm trainer train
docker compose --profile tools run --rm trainer promote          # API picks the model up automatically
docker compose --profile monitoring up -d  # optional Prometheus on :9090 scraping /metrics
```

Airflow login: user `admin`, password in `airflow_data/standalone_admin_password.txt`.

## API reference

| Method | Path | Notes |
|---|---|---|
| POST | `/predict` | `{"text": "..."}` → label, score (P(positive)), confidence, model_version, latency |
| POST | `/predict/batch` | `{"texts": [...]}` up to 100 |
| GET | `/health` | liveness + loaded model version (always 200, even with no model) |
| GET | `/model/info` | metadata + training metrics of the live model |
| POST | `/model/reload` | forces a reload; protected by `X-Admin-Token` if `ADMIN_TOKEN` is set |
| GET | `/metrics` | Prometheus: request counts, latency histogram, score histogram, OOV histogram, model version |

By default only **features and scores** are logged for drift (length, OOV rate, score), not the review text. Set `serving.log_text: true` if you need text for relabelling and have the right to store it.

## Project layout

```
configs/config.yaml          all settings (paths, model, thresholds)
src/sentiment_mlops/
  text.py                    shared normalisation (training == serving)
  data.py  synthetic.py      loading real data / generating demo data
  train.py  metrics.py       training, ONNX export, parity check, MLflow logging
  promote.py                 champion/challenger gate, promotion, MLflow alias
  predictor.py               ONNX Runtime inference (no sklearn needed)
  serving/                   FastAPI app, prediction log
  monitoring/drift.py        reference statistics + drift report
  simulate.py  cli.py        traffic simulator, command line
airflow/dags/                weekly retraining DAG
tests/                       28 tests
docker/  Dockerfile  docker-compose.yml
models/{current,candidate,archive}   created at runtime
```

## Measured results (synthetic data — not Amazon numbers)

| | Value |
|---|---|
| Test macro-F1 / accuracy, v1 (food only) | 0.944 / 0.947 |
| Same data after drift: live model vs retrained, on shared holdout | 0.867 → 0.943 macro-F1 |
| ONNX vs sklearn max probability difference | 1.3e-7 |
| Model-only inference, p95 (ONNX Runtime vs sklearn) | 0.03 ms vs 0.7 ms (about 20x) |
| End-to-end HTTP `/predict`, p95, single worker, localhost | 2.4 ms |
| ONNX file size | 81 KB (small synthetic vocabulary; real data will be larger) |

These come from synthetic reviews that are easy by design (the labels come from keyword templates), so the accuracy tells you the *pipeline* works, not how good the model is on real Amazon text. Replace them with your own numbers after running on real data. Latency numbers will also change with a 50,000-feature vocabulary.

## What was and was not verified

Verified while building this (Linux sandbox, Python 3.12): the full test suite; training, ONNX parity, MLflow logging and registry against both a local SQLite store and a real MLflow tracking server; a live uvicorn server including hot reload after promotion; the Airflow DAG executed end to end with real Airflow 2.10.5 in three scenarios (first run, no-change run that skips retraining, drift plus new data that retrains and promotes).

**Not** verified here: building the Docker images and running `docker-compose.yml` (no Docker in the sandbox). The Dockerfiles use the same commands that were tested directly, but expect to fix small things on first run (most likely file permissions on the bind-mounted folders; that is what `HOST_UID`/`HOST_GID` in `.env` are for). GitHub Actions CI has also not been run.

## Lessons baked into the design

These each caused a real failure while building the project, and each now has a test or a safeguard:

1. **ONNX needs a locale for lowercasing.** The ONNX `StringNormalizer` op fails to load without an `en_US.UTF-8` locale, which slim Docker images do not have. Lowercasing therefore happens in `normalize_text`, not in the ONNX graph.
2. **Training/serving skew from tokenisation.** scikit-learn drops one-letter tokens before forming bigrams; the ONNX tokenizer keeps them, so predictions differed by up to 0.086. The parity check caught it. Text is now pre-tokenised in one shared function.
3. **The drift reference must look like live traffic.** The first reference came from the labelled test set, which has no 3-star reviews, so normal traffic was flagged as drift. The reference now includes a proportional share of neutral reviews. Three different normal-traffic seeds now produce no alarm (and `tests/test_drift.py` checks this).
4. **Compare champion and challenger on the same data.** Each model's own test-set score is not comparable once the data changes. Both are scored on the candidate's holdout.

## Limitations and next steps

- Unsupervised drift only; add delayed-label evaluation if you can collect real feedback.
- The prediction log is a single JSONL file without rotation (fine for a demo; use a queue or a database in production).
- Linear model on bag-of-words: it misses sarcasm and negation beyond bigrams. A natural extension is a small transformer exported to ONNX, using the same pipeline unchanged.
- Add authentication/rate limiting in front of the API for anything public.
- Airflow runs in `standalone` mode here; use the official Helm chart or compose for a real deployment.

See `docs/RESUME_AND_INTERVIEW.md` for resume bullets and interview talking points.
