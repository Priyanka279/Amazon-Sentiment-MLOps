.PHONY: help install data train promote demo serve drift simulate-normal simulate-drift retrain test lint docker-up docker-down clean

PY ?= python
CLI = $(PY) -m sentiment_mlops.cli
export PYTHONPATH := $(CURDIR)/src

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

install:         ## install everything needed to train, serve and test
	$(PY) -m pip install -r requirements-dev.txt

data:            ## create synthetic demo data (skip this if data/raw/reviews.csv is the real dataset)
	$(CLI) generate-data --n 6000

train:           ## train a candidate model and log it to MLflow
	$(CLI) train

promote:         ## promote the candidate if it passes the gate
	$(CLI) promote

demo: data train promote   ## synthetic data -> train -> promote (first model live)
	@echo "Model is live in models/current. Start the API with: make serve"

serve:           ## run the API on http://localhost:8000 (docs at /docs)
	$(CLI) serve --port 8000

simulate-normal: ## log 600 normal production requests
	$(CLI) simulate --n 600 --domain food --seed 7

simulate-drift:  ## log 600 requests from a shifted distribution (electronics)
	$(CLI) simulate --n 600 --domain electronics --seed 8

drift:           ## run the drift report on logged traffic
	$(CLI) drift

retrain:         ## train + gate + promote in one go
	$(CLI) retrain

test:            ## run the test suite
	$(PY) -m pytest -q

lint:            ## static checks
	$(PY) -m ruff check src tests airflow

docker-up:       ## API + MLflow + Airflow (see README for the one-time .env step)
	docker compose up --build -d

docker-down:
	docker compose down

clean:           ## remove generated models, reports, logs and local MLflow data
	rm -rf models/candidate models/current models/archive reports data/predictions/*.jsonl mlflow.db mlruns mlartifacts .pytest_cache
