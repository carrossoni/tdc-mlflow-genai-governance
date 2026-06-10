"""RAG tool backed by Databricks Vector Search (used in BOTH demo modes).

The retriever call produces a RETRIEVER span in the trace, which is what the
predefined retrieval judges (RetrievalGroundedness/Relevance/Sufficiency)
inspect during evaluation.
"""

from functools import lru_cache

from langchain_core.tools import tool

from banco_agent import config


@lru_cache(maxsize=1)
def get_retriever(k: int = 4):
    from databricks_langchain import DatabricksVectorSearch

    vector_store = DatabricksVectorSearch(
        index_name=config.VS_INDEX_NAME,
        columns=["id", "doc_name"],
    )
    return vector_store.as_retriever(search_kwargs={"k": k})


@tool
def buscar_politicas_banco(consulta: str) -> str:
    """Busca nas políticas internas do Banco Floripa (tarifas, crédito, cartões, Pix, câmbio, LGPD, segurança, investimentos). Use sempre que a pergunta envolver regras, prazos, tarifas ou políticas do banco."""
    docs = get_retriever().invoke(consulta)
    return "\n\n".join(
        f"[{d.metadata.get('doc_name', 'doc')}] {d.page_content}" for d in docs
    )
