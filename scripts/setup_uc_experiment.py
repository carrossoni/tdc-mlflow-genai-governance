"""One-time: recreate the demo experiment with Unity Catalog trace storage.

UC trace storage can only be set at experiment creation — this renames the
old workspace-storage experiment, deletes it, and creates a fresh one whose
traces land in Delta tables (governanca_otel_spans/_logs/_annotations/_metrics
under demo_mlflow_ai_catalog.tdc_demo). Unlocks the Overview dashboards
(latency percentiles, tokens, cost, tool-call metrics).

After running this, re-run the demo pipeline (01..08 + monitoring notebook).
"""

import mlflow
from mlflow.entities.trace_location import UnityCatalog

from banco_agent import config

assert config.MODE == "databricks", "Run with MLFLOW_MODE=databricks"

EXPERIMENT = "/Shared/tdc-floripa-governanca"

mlflow.set_tracking_uri(f"databricks://{config.PROFILE}")
client = mlflow.MlflowClient()

old = client.get_experiment_by_name(EXPERIMENT)
if old:
    trace_loc = getattr(old, "trace_location", None)
    print(f"Renaming + deleting old experiment {old.experiment_id} ...")
    client.rename_experiment(old.experiment_id, f"{EXPERIMENT}-old")
    client.delete_experiment(old.experiment_id)

experiment = mlflow.set_experiment(
    experiment_name=EXPERIMENT,
    trace_location=UnityCatalog(
        catalog_name=config.UC_CATALOG,
        schema_name=config.UC_SCHEMA,
        table_prefix="governanca",
    ),
)
print(f"New UC-backed experiment: {experiment.experiment_id}")
print(f"Trace tables: {config.UC_CATALOG}.{config.UC_SCHEMA}.governanca_otel_*")

# The monitoring metrics job needs a SQL warehouse to query UC-stored traces
warehouse_id = (config.REPO_ROOT / ".env").read_text().split(
    "MLFLOW_TRACING_SQL_WAREHOUSE_ID="
)[-1].splitlines()[0].strip()
if warehouse_id and "<" not in warehouse_id:
    client.set_experiment_tag(
        experiment.experiment_id, "mlflow.monitoring.sqlWarehouseId", warehouse_id
    )
    print(f"Monitoring SQL warehouse tag set: {warehouse_id}")
else:
    print("WARNING: set MLFLOW_TRACING_SQL_WAREHOUSE_ID in .env and tag the "
          "experiment with mlflow.monitoring.sqlWarehouseId, or monitoring will fail.")
