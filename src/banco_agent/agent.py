"""Tool-calling agent: ChatDatabricks + deterministic tools + Vector Search RAG.

A deliberately simple, explicit loop (easy to follow on stage) that still
produces a rich trace: AGENT span -> LLM spans -> TOOL spans -> RETRIEVER span.
"""

from functools import lru_cache

import mlflow
from langchain_core.messages import HumanMessage, SystemMessage
from mlflow.entities import SpanType

from banco_agent import config
from banco_agent.prompts import load_system_prompt
from banco_agent.retriever import buscar_politicas_banco
from banco_agent.tools import consultar_cotacao, consultar_pacote_conta, consultar_status_cartao

TOOLS = [buscar_politicas_banco, consultar_cotacao, consultar_status_cartao, consultar_pacote_conta]
TOOL_MAP = {t.name: t for t in TOOLS}

MAX_TOOL_ROUNDS = 5


@lru_cache(maxsize=1)
def get_llm():
    from databricks_langchain import ChatDatabricks

    return ChatDatabricks(endpoint=config.LLM_ENDPOINT, temperature=0.1, max_tokens=1500)


@mlflow.trace(span_type=SpanType.AGENT, name="banco_floripa_agent")
def run_agent(
    question: str,
    system_prompt: str | None = None,
    prompt_uri: str | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
    tags: dict[str, str] | None = None,
) -> str:
    """Answer a customer question, calling tools/RAG as needed.

    Pass `prompt_uri` (e.g. "prompts:/catalog.schema.name@production") to load
    the system prompt from the Prompt Registry — loading it inside the trace
    links the exact prompt version to the trace (mlflow.linkedPrompts).
    """
    metadata = {}
    if user_id:
        metadata["mlflow.trace.user"] = user_id
    if session_id:
        metadata["mlflow.trace.session"] = session_id
    if metadata or tags:
        mlflow.update_current_trace(metadata=metadata or None, tags=tags)

    if prompt_uri:
        try:
            system_prompt = mlflow.genai.load_prompt(prompt_uri).template
        except Exception:
            print(f"[agent] could not load '{prompt_uri}', falling back to inline prompt")
    system_prompt = system_prompt or load_system_prompt()
    llm = get_llm().bind_tools(TOOLS)
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=question)]

    for _ in range(MAX_TOOL_ROUNDS):
        response = llm.invoke(messages)
        messages.append(response)
        if not response.tool_calls:
            return response.content
        for tool_call in response.tool_calls:
            tool = TOOL_MAP[tool_call["name"]]
            messages.append(tool.invoke(tool_call))

    return "Desculpe, não consegui concluir sua solicitação. Tente os canais oficiais do banco."


def predict_fn(question: str) -> str:
    """Entry point used by mlflow.genai.evaluate().

    Never raises: a transient LLM/tool failure becomes a visible answer
    (and a trace) instead of crashing the whole evaluation run.
    """
    try:
        return run_agent(question)
    except Exception as exc:  # noqa: BLE001
        return f"[erro do agente] {exc}"
