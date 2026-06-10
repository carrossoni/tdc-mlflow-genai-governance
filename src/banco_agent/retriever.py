"""RAG tool backed by Databricks Vector Search (used in BOTH demo modes).

Queries the index through the Databricks SDK (works with CLI OAuth profiles;
the databricks-vectorsearch client requires PAT/SP credentials instead).

The search is wrapped in a RETRIEVER span returning mlflow Documents — the
format the predefined retrieval judges (RetrievalGroundedness/Relevance/
Sufficiency) inspect during evaluation.
"""

from functools import lru_cache

import mlflow
from langchain_core.tools import tool
from mlflow.entities import Document, SpanType

from banco_agent import config


@lru_cache(maxsize=1)
def _workspace_client():
    from databricks.sdk import WorkspaceClient

    return WorkspaceClient(profile=config.PROFILE)


@mlflow.trace(span_type=SpanType.RETRIEVER, name="vector_search_banco_docs")
def search_policies(query: str, k: int = 4) -> list[Document]:
    response = _workspace_client().vector_search_indexes.query_index(
        index_name=config.VS_INDEX_NAME,
        columns=["id", "doc_name", "content"],
        query_text=query,
        num_results=k,
    )
    columns = [c.name for c in response.manifest.columns]
    documents = []
    for row in response.result.data_array or []:
        record = dict(zip(columns, row))
        documents.append(
            Document(
                page_content=record.get("content", ""),
                metadata={
                    "doc_uri": record.get("doc_name", ""),
                    "doc_name": record.get("doc_name", ""),
                },
                id=str(record.get("id", "")),
            )
        )
    return documents


@tool
def buscar_politicas_banco(consulta: str) -> str:
    """Busca nas políticas internas do Banco Floripa (tarifas, crédito, cartões, Pix, câmbio, LGPD, segurança, investimentos). Use sempre que a pergunta envolver regras, prazos, tarifas ou políticas do banco."""
    documents = search_policies(consulta)
    return "\n\n".join(
        f"[{d.metadata.get('doc_name', 'doc')}] {d.page_content}" for d in documents
    )
