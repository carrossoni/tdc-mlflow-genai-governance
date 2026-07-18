"""Local (OSS) AI Gateway setup for automatic monitoring scorers.

Automatic monitoring scorers run inside the MLflow *server* process, which has
no access to the IDE's Databricks OAuth session. Their judge LLM must therefore
be a ``gateway:/<endpoint>`` model backed by MLflow's native AI Gateway — a
chain stored in the tracking backend:

    secret (encrypted credential) -> model_definition (provider + model)
        -> gateway endpoint ("judge")

This module builds that chain idempotently so ``scripts/09_monitoring_setup.py``
can register + start LLM judges against ``gateway:/judge`` on OSS MLflow.

NOTE (experimental, MLflow 3.13): the gateway CRUD lives on the private tracking
store (``_get_store()``), not the public MlflowClient — the UI is its intended
front-end. We call the store directly and pin the behaviour with a smoke test
in the demo. If a future MLflow exposes a public API, migrate to it.

Credential caveat: the secret stores a literal token, and this demo reuses the
active profile's OAuth bearer token, which expires (~1h). Re-run the setup to
refresh it. For a long-lived monitor, use a durable PAT or OAuth M2M instead
(set DATABRICKS_JUDGE_TOKEN and adapt ``_resolve_token``).
"""

from __future__ import annotations

import os

from banco_agent import config

SECRET_NAME = os.getenv("GATEWAY_JUDGE_SECRET", "banco_judge_secret")
MODEL_DEF_NAME = os.getenv("GATEWAY_JUDGE_MODEL_DEF", "banco_judge_model")


def _resolve_token_and_host() -> tuple[str, str]:
    """Return a (bearer_token, host) pair for the judge endpoint.

    Prefers a durable PAT from DATABRICKS_JUDGE_TOKEN; otherwise falls back to
    the active profile's (short-lived) OAuth bearer token.
    """
    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient(profile=config.PROFILE)
    host = w.config.host
    token = os.getenv("DATABRICKS_JUDGE_TOKEN")
    if not token:
        # OAuth/other profile: mint a bearer token from the credential chain.
        token = w.config.authenticate()["Authorization"].split()[-1]
    return token, host


def ensure_gateway_judge() -> str:
    """Idempotently build the secret -> model_def -> endpoint chain.

    Returns the ``gateway:/<endpoint>`` model URI to hand to the judges.
    Safe to re-run: refreshes the secret token and reuses existing entities.
    """
    from mlflow.entities.gateway_endpoint import (
        GatewayEndpointModelConfig,
        GatewayModelLinkageType,
    )
    from mlflow.tracking._tracking_service.utils import _get_store

    store = _get_store()
    token, host = _resolve_token_and_host()
    secret_value = {"api_key": token}
    # The databricks provider calls the OpenAI-compatible serving endpoint.
    auth_config = {"api_base": host.rstrip("/") + "/serving-endpoints"}

    # 1) Secret — create, or refresh the token on an existing one (no list API,
    # so we detect "already exists" and update by id via the model definition).
    existing_md = next(
        (m for m in store.list_gateway_model_definitions() if m.name == MODEL_DEF_NAME),
        None,
    )
    if existing_md is not None:
        store.update_gateway_secret(
            secret_id=existing_md.secret_id,
            secret_value=secret_value,
            auth_config=auth_config,
        )
        secret_id = existing_md.secret_id
        model_def_id = existing_md.model_definition_id
    else:
        secret = store.create_gateway_secret(
            secret_name=SECRET_NAME,
            secret_value=secret_value,
            provider="databricks",
            auth_config=auth_config,
        )
        secret_id = secret.secret_id
        model_def = store.create_gateway_model_definition(
            name=MODEL_DEF_NAME,
            secret_id=secret_id,
            provider="databricks",
            model_name=config.LLM_ENDPOINT,
        )
        model_def_id = model_def.model_definition_id

    # 2) Endpoint — reuse if present, else create pointing at the model def.
    endpoint_name = config.GATEWAY_JUDGE_ENDPOINT
    try:
        store.get_gateway_endpoint(name=endpoint_name)
    except Exception:
        store.create_gateway_endpoint(
            name=endpoint_name,
            model_configs=[
                GatewayEndpointModelConfig(
                    model_definition_id=model_def_id,
                    linkage_type=GatewayModelLinkageType.PRIMARY,
                )
            ],
        )

    return f"gateway:/{endpoint_name}"
