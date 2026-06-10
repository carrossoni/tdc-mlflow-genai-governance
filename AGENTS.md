# AGENTS.md — mlflow-genai-governance

Conference demo repo for **TDC Floripa**: "Governança de IA Generativa na Prática: Como o MLflow garante Compliance e Rastreabilidade".

## What this repo is

A LangChain tool-calling agent ("Banco Floripa" customer-support assistant) instrumented with the **full MLflow GenAI feature set**: tracing, prompt registry, evaluation datasets, LLM judges (predefined, custom, guidelines), deterministic scorers, human feedback, production monitoring, and app versioning.

The same code runs in **two modes**, switched by the `MLFLOW_MODE` env var (`.env`):

| Mode | Tracking backend | Notes |
|------|-----------------|-------|
| `local` | OSS `mlflow server` at `http://localhost:5000` (SQLite backend) | Start with `make local-ui` |
| `databricks` | Managed MLflow on `https://fevm-demo-mlflow-ai.cloud.databricks.com` | Profile `FEVM-MLFLOW` in `~/.databrickscfg` |

**In both modes** the LLM, the LLM judges and the Vector Search index are served by Databricks (FMAPI). Only the MLflow tracking/registry backend changes — that's the talk's core message.

## Conventions

- **Demo-facing content (prompts, synthetic data, questions, guidelines, rationales) is in Portuguese.** Code, comments, variable names and commit messages are in English.
- Auth: OAuth via Databricks CLI profile only. Never hardcode tokens or write PATs to files.
- Package manager: `uv`. Run everything as `uv run python scripts/<n>.py` (or the `make` targets).
- Keep scripts linear and readable — they are executed live on stage. Prefer explicit code over abstractions.

## Layout

- `src/banco_agent/` — the agent: `config.py` (dual-mode MLflow setup), `tools.py` (deterministic fake-data tools), `retriever.py` (Databricks Vector Search retriever tool), `prompts.py` (Prompt Registry loader), `agent.py` (tool-calling loop).
- `scripts/00–07_*.py` — one script per talk section, numbered in presentation order. `00` provisions Databricks resources (UC schema, docs Delta table, VS endpoint+index).
- `notebooks/monitoring_setup.py` — Databricks notebook (source format). Production-monitoring scorer registration (`scorer.register()/.start()`) **only works from a workspace notebook**, not from a local IDE.
- `data/banco_docs/` — synthetic Portuguese bank policy docs used to build the Vector Search index.

## Critical: APIs move fast

`mlflow.genai` evolves quickly (this repo targets MLflow 3.11.x). **Before changing any MLflow call, verify the current signature in the official docs** — do not trust memorized APIs:

- OSS: https://mlflow.org/docs/latest/genai/ and https://mlflow.org/docs/latest/python_api/mlflow.genai.html
- Databricks: https://docs.databricks.com/aws/en/mlflow3/genai/
- LangChain + Databricks: https://docs.databricks.com/aws/en/large-language-models/langchain

Known footguns already encoded in this repo:
- `mlflow.langchain.autolog()` must be called **before** building chains/agents.
- OSS evaluation datasets require a SQL tracking backend (the default SQLite works; `mlflow ui` over file store does not).
- Predefined retrieval judges (`RetrievalGroundedness` etc.) need a `RETRIEVER` span in the trace.
- Production monitoring (`ScorerSamplingConfig`) is Databricks-only; results take ~15–20 min to appear. Registration only works from a workspace notebook (we submit it as a one-time serverless job).
- Monitoring also needs the **"Production Monitoring" Beta preview** enabled (Settings > Previews): without the flag, scorers register fine but the auto-created "Trace Metrics Computation Job" fails with 403 `PERMISSION_DENIED` and zero assessments appear. Re-trigger the job (`databricks jobs run-now`) after enabling.
- Custom monitoring scorers run serialized in a fresh env: **all imports must live inside the function** (a top-level `import re` yields `NameError` in every assessment).
- The experiment uses **UC trace storage** (`trace_location=UnityCatalog(...)`, tables `demo_mlflow_ai_catalog.tdc_demo.governanca_otel_*` — see `scripts/setup_uc_experiment.py`). This unlocks the Overview dashboards (latency percentiles, tokens, cost, tool calls) but requires `MLFLOW_TRACING_SQL_WAREHOUSE_ID` in `.env` for anything that queries traces (`search_traces`, eval, labeling). UC storage can only be set at experiment creation.
- Eval datasets in UC: max 2000 rows; each `merge_records()` creates a new version.
- `databricks-vectorsearch` (`VectorSearchClient`, under `DatabricksVectorSearch`) only accepts host+token or SP credentials — `retriever.py` mints a short-lived OAuth bearer token from the CLI profile and passes it via `client_args` (no PATs).
- **MLflow 3.13 harness bugs** (worked around in `scripts/04_evaluate.py`): (1) `get_trace(eval_request_id)` can race the trace exporter and return `None`, crashing `_get_new_expectations`/`batch_link_traces_to_run`; (2) a **second** `mlflow.genai.evaluate()` in the same process loses the eval-request-id mapping entirely, silently dropping every trace-based scorer — the script therefore runs each prompt version in its own subprocess. Re-test before removing when upgrading MLflow.
- The Databricks **Prompt Registry is a gated preview** — already enabled on this workspace (Settings > Previews; propagation takes a few minutes). `02_prompt_registry.py` falls back to in-code templates if it's ever disabled again. UC prompt: `demo_mlflow_ai_catalog.tdc_demo.banco_floripa_system`.
- Evaluating traces merged into a dataset: their `inputs` carry extra keys (`user_id`, `tags`, ...) that don't match `predict_fn(question)` — filter to curated rows before `evaluate()`.

## Running the demo

See `README.md` — it is the talk script (in Portuguese), section by section, with the command to run and what to show in each UI.
