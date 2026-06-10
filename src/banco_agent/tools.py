"""Deterministic tools with fake data — they exist to make the trace tree
interesting (TOOL spans) and to demo deterministic governance checks.
Tool names/descriptions are in Portuguese because the LLM sees them.
"""

import mlflow
from langchain_core.tools import tool
from mlflow.entities import SpanType

FAKE_RATES = {
    "USD": {"compra": 5.12, "venda": 5.31},
    "EUR": {"compra": 5.58, "venda": 5.79},
    "GBP": {"compra": 6.41, "venda": 6.65},
}

FAKE_CARDS = {
    "1001": {"cartao": "Floripa Mais", "final": "4242", "status": "ativo", "limite_disponivel": 7350.00},
    "1002": {"cartao": "Floripa Go", "final": "1199", "status": "bloqueado_preventivo", "limite_disponivel": 0.0},
    "1003": {"cartao": "Floripa Black", "final": "0007", "status": "ativo", "limite_disponivel": 18900.00},
}

FAKE_PACKAGES = {
    "essencial": {"mensalidade": 0.0, "saques": 4, "teds": 2},
    "conforto": {"mensalidade": 24.90, "saques": "ilimitado", "teds": 10},
    "premium": {"mensalidade": 59.90, "saques": "ilimitado", "teds": "ilimitado"},
}


@tool
@mlflow.trace(span_type=SpanType.TOOL)
def consultar_cotacao(moeda: str) -> str:
    """Consulta a cotação atual de compra e venda de uma moeda estrangeira (USD, EUR ou GBP) em reais."""
    rate = FAKE_RATES.get(moeda.upper())
    if not rate:
        return f"Moeda '{moeda}' não disponível. Moedas suportadas: USD, EUR, GBP."
    return (
        f"Cotação {moeda.upper()}: compra R$ {rate['compra']:.2f}, "
        f"venda R$ {rate['venda']:.2f} (já inclui o spread do banco; IOF não incluso)."
    )


@tool
@mlflow.trace(span_type=SpanType.TOOL)
def consultar_status_cartao(id_cliente: str) -> str:
    """Consulta o status do cartão de crédito de um cliente pelo ID do cliente (ex: 1001)."""
    card = FAKE_CARDS.get(id_cliente)
    if not card:
        return f"Cliente {id_cliente} não encontrado."
    return (
        f"Cartão {card['cartao']} (final {card['final']}): status {card['status']}, "
        f"limite disponível R$ {card['limite_disponivel']:.2f}."
    )


@tool
@mlflow.trace(span_type=SpanType.TOOL)
def consultar_pacote_conta(pacote: str) -> str:
    """Consulta mensalidade e franquias de um pacote de conta corrente (essencial, conforto ou premium)."""
    pkg = FAKE_PACKAGES.get(pacote.lower())
    if not pkg:
        return f"Pacote '{pacote}' não existe. Pacotes: essencial, conforto, premium."
    return (
        f"Pacote {pacote.capitalize()}: mensalidade R$ {pkg['mensalidade']:.2f}, "
        f"{pkg['saques']} saques/mês, {pkg['teds']} TEDs/mês."
    )
