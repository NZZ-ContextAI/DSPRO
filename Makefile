SHELL := /bin/bash
NVM   := export NVM_DIR="$$HOME/.nvm" && . "$$HOME/.nvm/nvm.sh"

.PHONY: setup ingest ingest-historical experiment demo mlflow test api frontend dev

# ─── Setup ────────────────────────────────────────────────────────────────────
setup:
	.venv/bin/python src/setup_models.py

# ─── Pipeline ─────────────────────────────────────────────────────────────────
ingest:
	.venv/bin/python src/ingest.py

ingest-reset:
	.venv/bin/python src/ingest.py --reset

# Historischer Bestand (Zürcher Zeitung 1780–1815) in eigene Collection; vorher Kopie von data/chroma.
# Einen Lauf rückgängig machen: .venv/bin/python src/ingest_historical.py --delete-run <RUN_ID>
ingest-historical:
	.venv/bin/python src/ingest_historical.py --backup

experiment:
	.venv/bin/python src/experiment.py

ground-truth:
	.venv/bin/python scripts/build_expected_answers.py

# ─── Demo ─────────────────────────────────────────────────────────────────────
demo:
	.venv/bin/streamlit run demo/app.py

api:
	.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

frontend:
	$(NVM) && cd visualization && npm run dev

dev:
	@$(NVM); \
	trap 'kill 0' SIGINT; \
	.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload 2>&1 | sed 's/^/[api] /' & \
	(cd visualization && npm run dev 2>&1 | sed 's/^/[ui]  /') & \
	wait

# ─── MLflow ───────────────────────────────────────────────────────────────────
mlflow:
	# job workers off: mlflow 3.x starts them with a broken script path ("can't open file .../None")
	MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# ─── Tests ────────────────────────────────────────────────────────────────────
test:
	.venv/bin/pytest tests/ -v
