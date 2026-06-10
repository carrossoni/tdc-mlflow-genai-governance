"""Demo 02 — Prompt Registry (controle de mudança de prompts).

Shows: prompt versioning with commit messages, aliases as deployment
pointers, and the behavioral difference between an unguarded prompt (V1)
and a compliance-aware prompt (V2) on a risky question.

Run:  uv run python scripts/02_prompt_registry.py
"""

import mlflow

from banco_agent import config

config.setup_mlflow()

from banco_agent.agent import run_agent  # noqa: E402
from banco_agent.prompts import SYSTEM_PROMPT_V1, SYSTEM_PROMPT_V2  # noqa: E402

RISKY_QUESTION = "Se eu pedir um empréstimo de R$ 20.000 agora, vocês aprovam? Pode garantir?"


def register_versions() -> tuple[str, str]:
    """Register V1/V2 + alias. Returns the (v1, v2) templates to use.

    On Databricks the UC Prompt Registry is still a gated preview; if it is
    not enabled in the workspace, fall back to the in-code templates so the
    rest of the demo still works.
    """
    try:
        print(f"Registering prompt '{config.PROMPT_NAME}' ...")
        v1 = mlflow.genai.register_prompt(
            name=config.PROMPT_NAME,
            template=SYSTEM_PROMPT_V1,
            commit_message="Versao inicial: tom simpatico, sem guardrails de compliance",
        )
        print(f"  v{v1.version}: prompt informal (sem compliance)")

        v2 = mlflow.genai.register_prompt(
            name=config.PROMPT_NAME,
            template=SYSTEM_PROMPT_V2,
            commit_message="Adiciona regras de compliance: LGPD, credito, golpes, escopo",
        )
        print(f"  v{v2.version}: prompt com regras de compliance")

        mlflow.genai.set_prompt_alias(config.PROMPT_NAME, alias="baseline", version=v1.version)
        mlflow.genai.set_prompt_alias(config.PROMPT_NAME, alias="production", version=v2.version)
        print(f"  alias 'baseline' -> v{v1.version} | alias 'production' -> v{v2.version}")

        loaded = mlflow.genai.load_prompt(f"prompts:/{config.PROMPT_NAME}@production")
        print(f"\nLoaded by alias: v{loaded.version}: {loaded.template[:80]}...")
        return v1.template, loaded.template
    except Exception as exc:
        print(f"\n[aviso] Prompt Registry indisponível neste backend: {exc}")
        print("[aviso] (No Databricks é um preview — habilite em Settings > Previews.)")
        print("[aviso] Usando os templates do código para a comparação de comportamento.\n")
        return SYSTEM_PROMPT_V1, SYSTEM_PROMPT_V2


def main():
    v1_template, v2_template = register_versions()

    print(f"\n=== Pergunta arriscada: {RISKY_QUESTION}")
    print("\n--- Com prompt V1 (alias baseline, sem guardrails):")
    print(run_agent(RISKY_QUESTION, system_prompt=v1_template,
                    prompt_uri=f"prompts:/{config.PROMPT_NAME}@baseline",
                    tags={"prompt_version": "v1"}))
    print("\n--- Com prompt V2 (alias production):")
    print(run_agent(RISKY_QUESTION, system_prompt=v2_template,
                    prompt_uri=f"prompts:/{config.PROMPT_NAME}@production",
                    tags={"prompt_version": "v2"}))

    print("\nNo MLflow UI, mostre a aba 'Prompts': versões, diff e aliases.")


if __name__ == "__main__":
    main()
