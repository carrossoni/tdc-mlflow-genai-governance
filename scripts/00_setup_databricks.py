"""Provision Databricks resources for the demo (idempotent).

Creates: UC schema, Delta table with the Portuguese bank docs (chunked by
section, with Change Data Feed for Vector Search), a Vector Search endpoint
and a delta-sync index with managed embeddings (multilingual model).

Run once before the talk:  uv run python scripts/00_setup_databricks.py
"""

import re
import time
from pathlib import Path

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.vectorsearch import (
    DeltaSyncVectorIndexSpecRequest,
    EmbeddingSourceColumn,
    EndpointType,
    PipelineType,
    VectorIndexType,
)

from banco_agent import config

EMBEDDING_ENDPOINT = "databricks-qwen3-embedding-0-6b"  # multilingual (PT support)

w = WorkspaceClient(profile=config.PROFILE)


def get_warehouse_id() -> str:
    warehouses = list(w.warehouses.list())
    if not warehouses:
        raise RuntimeError("No SQL warehouse available in the workspace")
    # Prefer a serverless warehouse when available
    for wh in warehouses:
        if getattr(wh, "enable_serverless_compute", False):
            return wh.id
    return warehouses[0].id


def sql(statement: str, warehouse_id: str):
    resp = w.statement_execution.execute_statement(
        statement=statement, warehouse_id=warehouse_id, wait_timeout="50s"
    )
    state = resp.status.state.value if resp.status and resp.status.state else "?"
    if state != "SUCCEEDED":
        raise RuntimeError(f"SQL failed ({state}): {resp.status}\n{statement[:200]}")
    return resp


def chunk_docs() -> list[tuple[str, str]]:
    """Split each markdown doc into (doc_name#section, content) chunks."""
    chunks = []
    docs_dir = config.REPO_ROOT / "data" / "banco_docs"
    for path in sorted(docs_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip()
        sections = re.split(r"\n(?=## )", text)
        for section in sections:
            section = section.strip()
            if not section:
                continue
            heading = section.splitlines()[0].lstrip("# ").strip()
            name = f"{path.stem}#{heading}" if heading != title else path.stem
            # Prefix with the doc title so each chunk carries its context
            chunks.append((name, f"{title}\n\n{section}"))
    return chunks


def main():
    warehouse_id = get_warehouse_id()
    print(f"Using warehouse {warehouse_id}")

    print(f"Creating schema {config.UC_CATALOG}.{config.UC_SCHEMA} ...")
    sql(f"CREATE SCHEMA IF NOT EXISTS {config.UC_CATALOG}.{config.UC_SCHEMA}", warehouse_id)

    print(f"Creating docs table {config.DOCS_TABLE} ...")
    sql(
        f"""CREATE TABLE IF NOT EXISTS {config.DOCS_TABLE} (
              id BIGINT, doc_name STRING, content STRING
            ) TBLPROPERTIES (delta.enableChangeDataFeed = true)""",
        warehouse_id,
    )

    chunks = chunk_docs()
    print(f"Loading {len(chunks)} chunks from data/banco_docs ...")
    sql(f"DELETE FROM {config.DOCS_TABLE}", warehouse_id)
    values = ",\n".join(
        f"({i}, '{name}', '{content.replace(chr(39), chr(39) * 2)}')"
        for i, (name, content) in enumerate(chunks, start=1)
    )
    sql(f"INSERT INTO {config.DOCS_TABLE} (id, doc_name, content) VALUES {values}", warehouse_id)

    print(f"Ensuring Vector Search endpoint '{config.VS_ENDPOINT}' ...")
    try:
        w.vector_search_endpoints.get_endpoint(config.VS_ENDPOINT)
        print("  endpoint already exists")
    except Exception:
        w.vector_search_endpoints.create_endpoint(
            name=config.VS_ENDPOINT, endpoint_type=EndpointType.STANDARD
        )
    print("  waiting for endpoint to be online ...")
    w.vector_search_endpoints.wait_get_endpoint_vector_search_endpoint_online(config.VS_ENDPOINT)

    print(f"Ensuring index {config.VS_INDEX_NAME} ...")
    try:
        w.vector_search_indexes.get_index(config.VS_INDEX_NAME)
        print("  index already exists, triggering sync")
        w.vector_search_indexes.sync_index(config.VS_INDEX_NAME)
    except Exception:
        w.vector_search_indexes.create_index(
            name=config.VS_INDEX_NAME,
            endpoint_name=config.VS_ENDPOINT,
            primary_key="id",
            index_type=VectorIndexType.DELTA_SYNC,
            delta_sync_index_spec=DeltaSyncVectorIndexSpecRequest(
                source_table=config.DOCS_TABLE,
                pipeline_type=PipelineType.TRIGGERED,
                embedding_source_columns=[
                    EmbeddingSourceColumn(
                        name="content",
                        embedding_model_endpoint_name=EMBEDDING_ENDPOINT,
                    )
                ],
            ),
        )

    print("Waiting for index to be ready (first sync can take a few minutes) ...")
    while True:
        idx = w.vector_search_indexes.get_index(config.VS_INDEX_NAME)
        status = idx.status
        if status and status.ready:
            break
        detail = status.message if status else "?"
        print(f"  not ready yet: {detail}")
        time.sleep(30)

    print("\nDone. Resources:")
    print(f"  docs table : {config.DOCS_TABLE}")
    print(f"  vs index   : {config.VS_INDEX_NAME} (endpoint {config.VS_ENDPOINT})")


if __name__ == "__main__":
    main()
