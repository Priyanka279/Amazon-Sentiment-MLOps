# Resume bullets and interview notes

Fill the `[brackets]` with **your own measured numbers on the real Amazon data**. Do not quote the synthetic-data numbers from the README as if they were real results.

## Resume bullets (pick 3-4)

- Built an end-to-end MLOps pipeline for Amazon review sentiment classification: scikit-learn model exported to ONNX and served via FastAPI + ONNX Runtime at [X] ms p95, with Prometheus metrics and zero-downtime model hot-reload.
- Tracked experiments and registered models in MLflow (params, metrics, artifacts, `champion` alias); added an automated champion/challenger gate that promotes a retrained model only if it beats the live model on a shared holdout ([X] → [Y] macro-F1 after a data shift).
- Implemented drift monitoring (PSI, KS test, out-of-vocabulary rate) on logged production traffic and an Airflow DAG that retrains weekly or when drift / new labelled data is detected.
- Added a training/serving parity check that caught a tokenisation mismatch between scikit-learn and ONNX Runtime (prediction differences up to 0.09), and wrote [28] tests plus a GitHub Actions CI pipeline; containerised the API and training environments with Docker.

Short version for a one-line project entry:
"Sentiment MLOps pipeline — Python, scikit-learn, ONNX Runtime, FastAPI, MLflow, Airflow, Docker; drift-triggered retraining with a champion/challenger promotion gate."

## Likely interview questions (and what the code answers)

**Why ONNX instead of pickling the sklearn model?**
Smaller serving image (no scikit-learn), faster single-request inference, no pickle-version coupling between training and serving. The parity check proves the exported model matches.

**How do you know the exported model is correct?**
`train.py` scores the test set with both and aborts if the max probability difference exceeds 1e-4. That check caught a real tokenisation mismatch during development.

**How do you detect drift without labels?**
Compare live inputs and outputs to reference statistics saved at training time: score distribution and review length (PSI), token counts (KS test), unseen-word rate. State the limitation: this shows the inputs changed, not that accuracy dropped.

**Why not just retrain on a schedule?**
The DAG does both: scheduled, plus triggered by drift or new data. The gate is what makes automatic retraining safe, since a bad retrain never reaches production.

**Why does the gate use a shared holdout?**
Each model's own test score is on different data once the dataset changes, so the numbers are not comparable. Scoring both on the candidate's holdout compares them fairly.

**What would you do with real production feedback?**
Join delayed labels to the prediction log by request id, track live accuracy, and use it as an additional promotion/rollback signal.

**What breaks at scale?**
The JSONL log (move to Kafka or a database), single-process serving (run several workers / replicas behind a load balancer), and Airflow standalone (use a real executor).
