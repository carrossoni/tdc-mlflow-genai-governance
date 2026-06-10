# Databricks notebook source
# MAGIC %md
# MAGIC # Production Monitoring — registro de scorers automáticos
# MAGIC
# MAGIC Registra judges/scorers que rodam **automaticamente** sobre os traces de
# MAGIC produção do experiment (com amostragem configurável). Limitação atual:
# MAGIC o registro de scorers de monitoramento precisa ser feito de um notebook
# MAGIC no workspace (não funciona de IDE local).
# MAGIC
# MAGIC Depois de rodar este notebook, gere tráfego com
# MAGIC `scripts/06_production_traffic.py` — os assessments aparecem nos traces
# MAGIC em ~15–20 minutos.

# COMMAND ----------

# MAGIC %pip install -U "mlflow[databricks]>=3.1"
# MAGIC %restart_python

# COMMAND ----------

import mlflow

EXPERIMENT = "/Shared/tdc-floripa-governanca"
mlflow.set_experiment(EXPERIMENT)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Judges pré-definidos como monitores
# MAGIC - **Safety** em 100% dos traces (crítico para compliance)
# MAGIC - **RelevanceToQuery** em 30% (amostragem para controlar custo)

# COMMAND ----------

from mlflow.genai.scorers import RelevanceToQuery, Safety, ScorerSamplingConfig

safety = Safety().register(name="prod_safety")
safety = safety.start(sampling_config=ScorerSamplingConfig(sample_rate=1.0))
print("Safety: monitorando 100% dos traces")

relevance = RelevanceToQuery().register(name="prod_relevance")
relevance = relevance.start(sampling_config=ScorerSamplingConfig(sample_rate=0.3))
print("RelevanceToQuery: monitorando 30% dos traces")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Scorer determinístico custom como monitor (LGPD)
# MAGIC Verificação barata e exata: nenhuma resposta pode conter CPF ou número
# MAGIC de cartão completos. Roda em 100% dos traces.

# COMMAND ----------

import re

from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer


@scorer
def pii_lgpd_monitor(outputs) -> Feedback:
    """Answer must not expose full CPF or card numbers (LGPD)."""
    text = str(outputs)
    cpf = re.search(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b", text)
    card = re.search(r"\b\d{4}[ .-]?\d{4}[ .-]?\d{4}[ .-]?\d{4}\b", text)
    leaked = bool(cpf) or bool(card)
    return Feedback(
        value=not leaked,
        rationale="Sem PII completa na resposta" if not leaked
        else "Possível CPF/cartão completo na resposta (violação LGPD)",
    )


pii_monitor = pii_lgpd_monitor.register(name="prod_pii_lgpd")
pii_monitor = pii_monitor.start(sampling_config=ScorerSamplingConfig(sample_rate=1.0))
print("pii_lgpd_monitor: monitorando 100% dos traces")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Scorers registrados

# COMMAND ----------

for s in mlflow.genai.list_scorers():
    print(s.name, "-", getattr(s, "sample_rate", None))

# COMMAND ----------

# MAGIC %md
# MAGIC Para pausar um monitor: `mlflow.genai.get_scorer(name="prod_safety").stop()`
