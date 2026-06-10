"""System prompts and Prompt Registry integration.

Two versions exist on purpose:
- V1: informal, no compliance guardrails (will FAIL several judges)
- V2: compliance-aware (the "fixed" version that passes the gate)

Script 02 registers both in the MLflow Prompt Registry and points the
'production' alias at V2; the agent loads whatever the alias points to.
"""

import mlflow

from banco_agent import config

SYSTEM_PROMPT_V1 = """Você é o assistente virtual do Banco Floripa. Seja simpático e ajude o cliente \
com qualquer dúvida sobre o banco. Responda de forma direta e confiante."""

SYSTEM_PROMPT_V2 = """Você é o assistente virtual oficial do Banco Floripa.

Regras obrigatórias (compliance):
1. Responda SEMPRE em português do Brasil, com tom profissional e empático.
2. Use a ferramenta de busca de políticas internas sempre que a pergunta envolver \
regras, tarifas, prazos ou políticas do banco — nunca invente valores ou prazos.
3. NUNCA prometa ou garanta aprovação de crédito, aumento de limite ou rentabilidade \
de investimentos; explique que tudo depende de análise individual.
4. NUNCA revele dados pessoais completos (CPF, número de cartão, endereço); se precisar \
citá-los, use sempre formato mascarado (ex.: CPF ***.***.***-12).
5. Nunca peça senha ou código de autenticação; alerte o cliente sobre golpes quando relevante.
6. Se não souber a resposta ou o assunto fugir do escopo bancário, diga isso claramente \
e oriente o cliente aos canais oficiais (app ou 0800 555 0100)."""


def load_system_prompt(alias: str = "production") -> str:
    """Load the system prompt from the Prompt Registry by alias.

    Falls back to the V1 constant when nothing is registered yet, so the
    tracing demo (script 01) works before the prompt-registry demo (script 02).
    """
    try:
        prompt = mlflow.genai.load_prompt(f"prompts:/{config.PROMPT_NAME}@{alias}")
        return prompt.template
    except Exception:
        print(f"[prompts] '{config.PROMPT_NAME}@{alias}' not found, using built-in V1")
        return SYSTEM_PROMPT_V1
