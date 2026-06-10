"""Demo 07 — App versioning (rastreabilidade da versão do código).

Shows: LoggedModel as the version hub — every trace produced while a
version is active gets linked to it, so you can answer "which version of
the agent produced this answer?" (audit) and compare versions over time.

Run:  uv run python scripts/07_app_version.py
"""

import subprocess

import mlflow

from banco_agent import config

config.setup_mlflow()

from banco_agent.agent import run_agent  # noqa: E402


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=config.REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "sem-git"


def main():
    commit = git_commit()
    model_name = f"banco-floripa-agent-{commit}"

    # Tie this process to an app version (LoggedModel named after the commit)
    active = mlflow.set_active_model(name=model_name)
    print(f"Active LoggedModel: {model_name} (id={active.model_id})")

    mlflow.log_model_params(
        model_id=active.model_id,
        params={
            "llm_endpoint": config.LLM_ENDPOINT,
            "git_commit": commit,
            "prompt": f"{config.PROMPT_NAME}@production",
        },
    )

    for question in [
        "Qual o prazo para a ouvidoria responder uma reclamação?",
        "Universitário tem desconto na mensalidade da conta?",
    ]:
        print(f"\n=== {question}")
        print(run_agent(question, tags={"app_version": model_name}))

    print("\nNa UI, abra a aba 'Versions'/'Models' do experiment e mostre que os")
    print("traces ficam vinculados à versão (commit) do agente — auditoria completa:")
    print("pergunta -> resposta -> trace -> versão do código + prompt + endpoint.")


if __name__ == "__main__":
    main()
