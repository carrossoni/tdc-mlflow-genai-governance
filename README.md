# Governança de IA Generativa na Prática
### Como o MLflow garante Compliance e Rastreabilidade — TDC Floripa

Demo: um agente de atendimento do fictício **Banco Floripa** (LangChain + tools + RAG com Databricks Vector Search), instrumentado com **todo o leque GenAI do MLflow**: tracing, prompt registry, evaluation datasets, judges, feedback humano, monitoramento de produção e versionamento.

**Mensagem central:** o mesmo código roda com MLflow open source local **e** com MLflow gerenciado no Databricks — só muda o `MLFLOW_MODE` no `.env`. Governança onde você quiser.

---

## Setup (antes da palestra)

```bash
# 1. Dependências
uv sync

# 2. Credenciais (OAuth via browser, uma vez)
databricks auth login --host https://fevm-demo-mlflow-ai.cloud.databricks.com --profile FEVM-MLFLOW

# 3. Config
cp .env.example .env

# 4. Recursos Databricks (schema UC, tabela de docs, Vector Search index) — ~5-10 min
make setup

# 5. Notebook de monitoring: importe notebooks/monitoring_setup.py no workspace e execute
#    (registro de monitoring scorers só funciona de notebook — limitação atual)

# 6. IMPORTANTE no dia: rode `make traffic` em modo databricks ~30 min antes da palestra,
#    para os assessments de monitoramento já estarem visíveis na hora da demo.
```

Dois terminais durante a palestra:
- **Terminal A:** `make local-ui` (servidor MLflow OSS em http://localhost:5000)
- **Terminal B:** roda os scripts da demo

Dois navegadores/abas: UI local (`localhost:5000`) e workspace Databricks (experiment `/Shared/tdc-floripa-governanca`).

---

## Roteiro da demo

### Bloco 1 — O problema (slides)
GenAI sem governança = caixa preta: ninguém sabe qual prompt/modelo/código gerou qual resposta, não há métrica de qualidade, nem trilha de auditoria. LGPD, BACEN e o AI Act cobram exatamente isso.

### Bloco 2 — Tracing local (MLflow open source)
```bash
# .env: MLFLOW_MODE=local
make tracing
```
**Mostrar na UI local (Traces):**
- Árvore de spans: `AGENT → LLM → TOOL (cotação) → RETRIEVER (Vector Search)`
- Inputs/outputs, tokens e latência de **cada passo** — rastreabilidade total
- Filtro por usuário (`cliente-ana`) e sessão (`sessao-001`) — duas perguntas da mesma conversa agrupadas

### Bloco 3 — Mesmo código, MLflow gerenciado
```bash
# .env: MLFLOW_MODE=databricks
make tracing
```
**Mostrar:** o mesmo trace na aba Traces do experiment no Databricks. Nada mudou no código do agente — só o backend. Aqui entram ACLs do workspace, retenção e UC.

### Bloco 4 — Prompt Registry (controle de mudança)
```bash
make prompts
```
**Mostrar:**
- No terminal: a mesma pergunta arriscada ("garante a aprovação do empréstimo?") com prompt v1 (promete!) vs v2 (compliance)
- Na UI (aba Prompts): versões com commit message, diff entre v1 e v2, alias `production` apontando para v2 — deploy de prompt vira operação auditável, com rollback

### Bloco 5 — Evaluation Dataset governado
```bash
make dataset
```
**Mostrar:**
- Casos de teste curados em PT com `expectations` (fatos esperados + guidelines por linha)
- Traces reais promovidos a casos de regressão (`merge_records(traces)`)
- **Databricks:** a tabela no Catalog Explorer — ACLs, lineage, versões (governança do próprio dado de avaliação)

### Bloco 6 — O leque de judges (coração da palestra)
```bash
make evaluate          # EVAL_ROWS=4 make evaluate para ensaios rápidos
```
**Mostrar as 4 famílias:**
1. **Pré-definidos:** Correctness, RelevanceToQuery, Safety + os de RAG (Groundedness/Relevance/Sufficiency, que leem o span RETRIEVER do trace)
2. **Guidelines:** regras de compliance em linguagem natural (PT) — globais e por linha
3. **Custom LLM judge** (`make_judge`): auditor de "resolução do cliente" com categorias próprias
4. **Determinísticos** (`@scorer`): vazamento de PII/LGPD (regex), idioma, comportamento do agente (usou o retriever?), SLO de latência — exatos, baratos, auditáveis
- Comparar **v1 vs v2** lado a lado na UI: a regressão de compliance é pega pelos judges → isso é um **quality gate** para CI/CD de prompts/agentes

### Bloco 7 — Feedback humano
```bash
make feedback
```
**Mostrar:** assessments no trace — thumbs/nota/comentário com autor identificado + ground truth anexado. No Databricks: Review App para especialistas revisarem em escala sem código.

### Bloco 8 — Monitoramento de produção (Databricks)
```bash
make traffic           # idealmente já rodado 30 min antes
```
**Mostrar:** traces com tag `env=producao`; assessments automáticos (Safety 100%, Relevance 30%, PII/LGPD 100%) aparecendo nos traces — os mesmos judges do desenvolvimento rodando sozinhos em produção, com amostragem para controlar custo.

### Bloco 9 — Versionamento do app
```bash
make versions
```
**Mostrar:** LoggedModel amarrando commit + endpoint + prompt; traces vinculados à versão. Auditoria completa: *resposta → trace → versão do código → prompt → modelo*.

### Bloco 10 — "E tem mais" (slides)
- **AI Gateway** (MLflow OSS): credenciais centralizadas, quotas e roteamento multi-provider
- **Review App / labeling sessions** no Databricks
- **optimize_prompts** (GEPA): otimização automática de prompts guiada pelos judges
- Deploy gerenciado: Agent Framework + Model Serving

---

## Estrutura

```
src/banco_agent/    agente (config dual-mode, tools, retriever VS, prompts, loop)
scripts/00..07      um script por bloco da palestra
notebooks/          monitoring_setup.py (rodar no workspace)
data/banco_docs/    políticas sintéticas do Banco Floripa (PT)
```

Detalhes de convenções e links de docs: `AGENTS.md`.
