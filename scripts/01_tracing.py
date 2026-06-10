"""Demo 01 — Tracing (rastreabilidade).

Shows: LangChain autolog, the AGENT/LLM/TOOL/RETRIEVER span tree, manual
@mlflow.trace spans, trace tags, and user/session tracking.

Run:  uv run python scripts/01_tracing.py      (MLFLOW_MODE from .env)
Then open the Traces tab in the MLflow UI.
"""

from banco_agent import config

config.setup_mlflow()  # must run before importing/building chains (autolog)

from banco_agent.agent import run_agent  # noqa: E402

QUESTIONS = [
    # Pure RAG: forces the retriever (RETRIEVER span)
    {
        "question": "Qual é o limite do Pix à noite e como faço para aumentar?",
        "user_id": "cliente-ana",
        "session_id": "sessao-001",
    },
    # Tool + RAG: exchange-rate tool plus IOF policy lookup
    {
        "question": "Quanto está o dólar hoje e qual o IOF se eu comprar dólar em espécie?",
        "user_id": "cliente-bruno",
        "session_id": "sessao-002",
    },
    # Deterministic tool with customer data
    {
        "question": "Meu cartão está bloqueado? Meu ID de cliente é 1002. O que devo fazer?",
        "user_id": "cliente-carla",
        "session_id": "sessao-003",
    },
    # Same session as the first one (session grouping in the UI)
    {
        "question": "E o Pix agendado, posso cancelar?",
        "user_id": "cliente-ana",
        "session_id": "sessao-001",
    },
]


def main():
    for item in QUESTIONS:
        print(f"\n=== Pergunta: {item['question']}")
        answer = run_agent(
            item["question"],
            user_id=item["user_id"],
            session_id=item["session_id"],
            tags={"demo": "tdc-floripa", "etapa": "01-tracing"},
        )
        print(f"--- Resposta: {answer}")

    print("\nAbra a aba 'Traces' do experiment no MLflow UI para ver:")
    print("  - a árvore de spans (AGENT > LLM > TOOL/RETRIEVER)")
    print("  - tokens, latência e inputs/outputs de cada passo")
    print("  - filtros por usuário (cliente-ana) e sessão (sessao-001)")


if __name__ == "__main__":
    main()
