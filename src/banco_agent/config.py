"""Dual-mode MLflow configuration.

MLFLOW_MODE=local      -> OSS MLflow tracking server (http://localhost:5000)
MLFLOW_MODE=databricks -> managed MLflow on the Databricks workspace

The LLM, judges and Vector Search index are served by Databricks in BOTH
modes (via the DATABRICKS_CONFIG_PROFILE OAuth profile) — only the MLflow
backend changes.
"""

import os
from pathlib import Path

import mlflow
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

MODE = os.getenv("MLFLOW_MODE", "local")
PROFILE = os.getenv("DATABRICKS_CONFIG_PROFILE", "FEVM-MLFLOW")

LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-claude-sonnet-4-5")

UC_CATALOG = os.getenv("UC_CATALOG", "main")
UC_SCHEMA = os.getenv("UC_SCHEMA", "tdc_demo")
VS_ENDPOINT = os.getenv("VS_ENDPOINT", "tdc-vs-endpoint")
VS_INDEX_NAME = os.getenv("VS_INDEX_NAME", f"{UC_CATALOG}.{UC_SCHEMA}.banco_docs_index")
EVAL_DATASET_UC = os.getenv("EVAL_DATASET_UC", f"{UC_CATALOG}.{UC_SCHEMA}.banco_eval_dataset")

DOCS_TABLE = f"{UC_CATALOG}.{UC_SCHEMA}.banco_docs"

# Prompt registry: plain name locally, UC three-level name on Databricks
PROMPT_NAME = (
    f"{UC_CATALOG}.{UC_SCHEMA}.banco_floripa_system"
    if MODE == "databricks"
    else "banco_floripa_system"
)


def setup_mlflow() -> str:
    """Point MLflow at the right backend and enable LangChain auto-tracing.

    Call this before building any chain/agent (autolog must come first).
    Returns the active mode.
    """
    if MODE == "databricks":
        mlflow.set_tracking_uri(f"databricks://{PROFILE}")
        mlflow.set_registry_uri(f"databricks-uc://{PROFILE}")
        mlflow.set_experiment(
            os.getenv("MLFLOW_EXPERIMENT_DATABRICKS", "/Shared/tdc-floripa-governanca")
        )
    else:
        mlflow.set_tracking_uri(os.getenv("MLFLOW_LOCAL_URI", "http://localhost:5000"))
        mlflow.set_experiment(
            os.getenv("MLFLOW_EXPERIMENT_LOCAL", "tdc-floripa-governanca")
        )

    mlflow.langchain.autolog()
    print(f"[config] MLflow mode={MODE} tracking_uri={mlflow.get_tracking_uri()}")
    return MODE


def judge_model() -> str:
    """Model URI used by LLM judges in each mode."""
    if MODE == "databricks":
        return os.getenv("JUDGE_MODEL_DATABRICKS", "databricks")
    return os.getenv("JUDGE_MODEL_LOCAL", f"databricks:/{LLM_ENDPOINT}")


# Native AI Gateway endpoint name backing the OSS monitoring judges. The chain
# (secret -> model_definition -> endpoint) is built by banco_agent.gateway_oss.
GATEWAY_JUDGE_ENDPOINT = os.getenv("GATEWAY_JUDGE_ENDPOINT", "judge")


def monitor_judge_model() -> str:
    """Model URI for judges registered as *automatic monitors*.

    Monitors run inside the MLflow server process, which lacks the IDE's
    Databricks OAuth session. On Databricks the managed backend runs the judge
    natively; in local/OSS mode the judge must be a `gateway:/<endpoint>` model
    (see banco_agent.gateway_oss.ensure_gateway_judge, which builds the chain
    and returns this same URI).
    """
    if MODE == "databricks":
        return os.getenv("JUDGE_MODEL_DATABRICKS", "databricks")
    return f"gateway:/{GATEWAY_JUDGE_ENDPOINT}"
