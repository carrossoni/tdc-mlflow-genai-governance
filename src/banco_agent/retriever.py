"""RAG tool backed by Databricks Vector Search (used in BOTH demo modes).

Uses the native databricks-langchain DatabricksVectorSearch retriever, so
LangChain autolog records the query as a RETRIEVER span returning Documents
— the format the predefined retrieval judges (RetrievalGroundedness/
Relevance/Sufficiency) inspect during evaluation.

Auth note: the underlying VectorSearchClient does not read CLI OAuth
profiles, only host+token env vars — so we mint a short-lived OAuth access
token from the profile (no PATs involved) before building the client.
"""

from functools import lru_cache

from langchain_core.tools import tool

from banco_agent import config


def _oauth_client_args() -> dict:
    """Mint a short-lived OAuth access token from the CLI profile.

    VectorSearchClient only understands host+token (or SP id/secret), so we
    exchange the profile's OAuth session for a bearer token at startup.
    """
    from databricks.sdk import WorkspaceClient

    cfg = WorkspaceClient(profile=config.PROFILE).config
    token = cfg.authenticate()["Authorization"].removeprefix("Bearer ")
    return {"workspace_url": cfg.host, "personal_access_token": token}


@lru_cache(maxsize=1)
def get_retriever(k: int = 4):
    from databricks_langchain import DatabricksVectorSearch

    vector_store = DatabricksVectorSearch(
        index_name=config.VS_INDEX_NAME,
        columns=["id", "doc_name"],
        client_args=_oauth_client_args(),
    )
    return vector_store.as_retriever(search_kwargs={"k": k})


@tool
def buscar_politicas_banco(consulta: str) -> str:
    """Busca nas políticas internas do Banco Floripa (tarifas, crédito, cartões, Pix, câmbio, LGPD, segurança, investimentos). Use sempre que a pergunta envolver regras, prazos, tarifas ou políticas do banco."""
    documents = get_retriever().invoke(consulta)
    return "\n\n".join(
        f"[{d.metadata.get('doc_name', 'doc')}] {d.page_content}" for d in documents
    )
