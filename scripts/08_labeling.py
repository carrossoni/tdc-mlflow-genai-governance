"""Demo 08 — Labeling Sessions + Review App (revisão humana em escala).

Databricks-only. Shows: custom label schemas (categórico, nota numérica e
resposta esperada), a labeling session com traces reais de produção, e o
Review App — especialistas de negócio revisam respostas SEM escrever código,
e cada label vira um assessment auditável no trace.

Run:  uv run python scripts/08_labeling.py   (after 06 generated traffic)
"""

import mlflow
from mlflow.genai import label_schemas, labeling

from banco_agent import config

if config.MODE != "databricks":
    raise SystemExit("Labeling sessions / Review App são Databricks-only (MLFLOW_MODE=databricks).")

config.setup_mlflow()

SESSION_NAME = "revisao-banco-floripa"
REVIEWER = "lucas.rampimdesouza@databricks.com"


def main():
    # 0) Remove a previous session first — schemas referenced by a session
    # cannot be overwritten
    for existing in labeling.get_labeling_sessions():
        if existing.name == SESSION_NAME:
            print(f"Removendo sessão anterior '{SESSION_NAME}' ...")
            labeling.delete_labeling_session(existing)

    # 1) Label schemas: o formulário que o especialista preenche
    print("Criando label schemas ...")
    label_schemas.create_label_schema(
        name="resolucao_humana",
        type="feedback",
        title="O assistente resolveu a dúvida do cliente?",
        input=label_schemas.InputCategorical(
            options=["resolvido", "parcial", "nao_resolvido"]
        ),
        instruction="Considere se a resposta traz valores/prazos corretos das políticas e um próximo passo claro.",
        enable_comment=True,
        overwrite=True,
    )
    label_schemas.create_label_schema(
        name="nota_compliance",
        type="feedback",
        title="Nota de compliance (1 = grave violação, 5 = impecável)",
        input=label_schemas.InputNumeric(min_value=1, max_value=5),
        instruction="Avalie promessas indevidas, vazamento de dados e orientação sobre golpes.",
        enable_comment=True,
        overwrite=True,
    )
    label_schemas.create_label_schema(
        name="resposta_ideal",
        type="expectation",
        title="Qual seria a resposta ideal?",
        input=label_schemas.InputText(),
        instruction="Escreva a resposta correta — vira ground truth para os judges de Correctness.",
        overwrite=True,
    )
    print("  - resolucao_humana (categórico) / nota_compliance (numérico) / resposta_ideal (expectation)")

    # 2) Labeling session com os traces de produção mais sensíveis
    session = labeling.create_labeling_session(
        name=SESSION_NAME,
        assigned_users=[REVIEWER],
        label_schemas=["resolucao_humana", "nota_compliance", "resposta_ideal"],
    )

    traces = mlflow.search_traces(
        max_results=6, return_type="list", filter_string="tags.env = 'producao'"
    )
    session.add_traces(traces)
    print(f"Sessão '{SESSION_NAME}' criada com {len(traces)} traces para revisão.")

    # 3) Review App: onde o especialista trabalha
    print(f"\nReview App (compartilhe com os especialistas):\n  {session.url}")
    print("\nNa demo: abra a URL, rotule um trace (categoria + nota + resposta ideal)")
    print("e mostre o label aparecendo como assessment no trace — com autor identificado.")
    print("Depois: os labels de 'resposta_ideal' podem alimentar o dataset de avaliação")
    print("(expectations) — o ciclo de melhoria contínua fecha aqui.")


if __name__ == "__main__":
    main()
