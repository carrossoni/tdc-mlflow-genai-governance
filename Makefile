.PHONY: install local-ui setup tracing prompts dataset evaluate feedback traffic versions labeling monitoring

install:
	uv sync

# Start the OSS MLflow tracking server (SQLite backend by default since 3.7).
local-ui:
	uv run mlflow server --host 127.0.0.1 --port 5000

setup:
	uv run python scripts/00_setup_databricks.py
	uv run python scripts/00_setup_uc_experiment.py
	uv run python scripts/00_monitoring_setup.py

tracing:
	uv run python scripts/01_tracing.py

prompts:
	uv run python scripts/02_prompt_registry.py

dataset:
	uv run python scripts/03_eval_dataset.py

evaluate:
	uv run python scripts/04_evaluate.py

feedback:
	uv run python scripts/05_feedback.py

traffic:
	uv run python scripts/06_production_traffic.py

versions:
	uv run python scripts/07_app_version.py

labeling:
	uv run python scripts/08_labeling.py
