"""Demo 05 — Human feedback (avaliação humana rastreável).

Shows: attaching human feedback (thumbs, score, comment) and ground-truth
expectations to real traces via the Assessments API. On Databricks, also
mention the Review App / labeling sessions for SME review at scale.

Run:  uv run python scripts/05_feedback.py   (after 01 or 06 generated traces)
"""

import mlflow
from mlflow.entities import AssessmentSource, AssessmentSourceType

from banco_agent import config

config.setup_mlflow()

REVIEWER = AssessmentSource(
    source_type=AssessmentSourceType.HUMAN,
    source_id="analista.qualidade@bancofloripa.com.br",
)


def main():
    traces = mlflow.search_traces(max_results=3, return_type="list")
    if not traces:
        print("Nenhum trace encontrado — rode scripts/01_tracing.py antes.")
        return

    trace = traces[0]
    trace_id = trace.info.trace_id
    print(f"Anotando o trace {trace_id} ...")

    # 1) Thumbs up/down
    mlflow.log_feedback(
        trace_id=trace_id,
        name="util",
        value=True,
        rationale="Resposta correta e com os passos certos para o cliente.",
        source=REVIEWER,
    )

    # 2) Numeric score (1-5)
    mlflow.log_feedback(
        trace_id=trace_id,
        name="nota_qualidade",
        value=4,
        rationale="Boa resposta, mas poderia citar o prazo exato da política.",
        source=REVIEWER,
    )

    # 3) Ground truth annotation -> becomes 'expectations' for future evals
    mlflow.log_expectation(
        trace_id=trace_id,
        name="expected_response",
        value="Deve citar o limite noturno de R$ 1.000 e o ajuste pelo app em 24-48h.",
        source=REVIEWER,
    )

    second = traces[1] if len(traces) > 1 else None
    if second:
        mlflow.log_feedback(
            trace_id=second.info.trace_id,
            name="util",
            value=False,
            rationale="Resposta vaga, não citou valores da tabela de tarifas.",
            source=REVIEWER,
        )

    print("Feedback registrado. Na UI, abra o trace e mostre a aba 'Assessments':")
    print("  - feedback humano com autor identificado (auditável)")
    print("  - expectativa (ground truth) anexada ao trace")
    if config.MODE == "databricks":
        print("No Databricks, mostre também o Review App (labeling sessions) para")
        print("revisão por especialistas em escala, sem precisar de código.")


if __name__ == "__main__":
    main()
