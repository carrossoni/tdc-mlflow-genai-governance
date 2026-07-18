# Governança de IA Generativa na Prática
### Como o MLflow garante Compliance e Rastreabilidade — TDC Floripa

Demo: um agente de atendimento do fictício **Banco Floripa** (LangChain + tools + RAG com Databricks Vector Search), instrumentado com **todo o leque GenAI do MLflow**: tracing, prompt registry, evaluation datasets, judges, feedback humano, monitoramento de produção e versionamento.

**Foco da demo: MLflow gerenciado no Databricks** (`MLFLOW_MODE=databricks`, default). O mesmo código também roda com MLflow open source local (`MLFLOW_MODE=local` + `make local-ui`) — útil como abertura para mostrar que a API é a mesma e a governança vai junto para onde o código for.

---

## Setup (antes da palestra)

```bash
# 1. Dependências
uv sync

# 2. Credenciais (OAuth via browser, uma vez)
databricks auth login --host https://fevm-demo-mlflow-ai.cloud.databricks.com --profile FEVM-MLFLOW

# 3. Config (preencha MLFLOW_TRACING_SQL_WAREHOUSE_ID com um warehouse do
#    workspace — obrigatório porque os traces ficam em tabelas UC)
cp .env.example .env

# 4a. Cria catálogo e schema UC, tabela de docs, Vector Search index,
#    experimento e monitoring scorers
make setup

# 5. IMPORTANTE no dia: rode `make traffic` em modo databricks ~30 min antes da palestra,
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

### Bloco 2 — Tracing (rastreabilidade total)
```bash
make tracing
```
**Mostrar na aba Traces do experiment:**
- Árvore de spans: `AGENT → LLM → TOOL (cotação) → RETRIEVER (Vector Search)`
- Inputs/outputs, tokens e latência de **cada passo** — rastreabilidade total
- Filtro por usuário (`cliente-ana`) e sessão (`sessao-001`) — duas perguntas da mesma conversa agrupadas

### Bloco 3 (opcional) — Mesmo código, MLflow open source
```bash
# .env: MLFLOW_MODE=local  (+ make local-ui em outro terminal)
make tracing
```
**Mostrar:** o mesmo trace na UI local (`localhost:5000`). Nada mudou no código do agente — só o backend. Mensagem: a API de governança é aberta; o Databricks adiciona UC, ACLs, monitoring gerenciado e Review App.

### Bloco 4 — Prompt Registry (controle de mudança)
```bash
make prompts
```
**Mostrar:**
- No terminal: a mesma pergunta arriscada ("garante a aprovação do empréstimo?") com prompt v1 (promete!) vs v2 (compliance)
- Na UI (aba Prompts): versões com commit message, diff entre v1 e v2, alias `production` apontando para v2 — deploy de prompt vira operação auditável, com rollback

> Nota: no Databricks o Prompt Registry (UC) é preview — já habilitado neste workspace (Settings > Previews). No modo databricks o prompt vira um asset do Unity Catalog (`demo_mlflow_ai_catalog.tdc_demo.banco_floripa_system`) com ACLs e lineage; cada ensaio adiciona novas versões (e isso é parte da história de auditoria).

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
make evaluate          # roda v1 e v2 (cada um em um subprocesso)
# Variação: EVAL_PROMPT=v2 make evaluate (roda uma única versão)
```
**Mostrar as 4 famílias (17 scorers):**
1. **Pré-definidos (10):** Correctness, RelevanceToQuery, Safety, Completeness, Fluency + RAG (RetrievalGroundedness/Relevance/Sufficiency, que leem o span RETRIEVER) + tool-calling (ToolCallCorrectness/ToolCallEfficiency, que auditam as decisões de ferramenta do agente no trace)
2. **Guidelines (2):** regras de compliance em linguagem natural (PT) — globais (`Guidelines`) e por linha do dataset (`ExpectationsGuidelines`)
3. **Custom LLM judges (2, `make_judge`):** `resolucao_cliente` (categórico: resolvido/parcial/não resolvido) e `sem_promessa_indevida` (booleano → vira métrica de gate)
4. **Determinísticos (4, `@scorer`):** vazamento de PII/LGPD (regex), idioma, comportamento do agente (usou o retriever?), SLO de latência — exatos, baratos, auditáveis
- Comparar **v1 vs v2** lado a lado na UI: a regressão de compliance é pega pelos judges → isso é um **quality gate** para CI/CD de prompts/agentes
- Momento forte: abrir o **rationale** das falhas de `expectations_guidelines` — o judge explica, em texto, exatamente qual regra de compliance a resposta violou (ex.: faltou "rentabilidade passada não garante rentabilidade futura")

### Bloco 7 — Feedback humano e revisão em escala
```bash
make feedback   # assessments via API: thumbs/nota/comentário + ground truth
make labeling   # label schemas + labeling session + Review App
```
**Mostrar:**
- Assessments no trace com autor identificado (auditável) + expectativa (ground truth) anexada
- **Label schemas** customizados: categoria de resolução, nota de compliance (1–5) e resposta ideal (expectation)
- **Review App** (URL impressa pelo script): especialista de negócio rotula traces reais **sem código**; cada label vira assessment no trace; "resposta_ideal" alimenta o dataset de avaliação — fecha o ciclo de melhoria contínua

### Bloco 8 — Monitoramento de produção
```bash
make monitoring        # registra e inicia os monitores (OSS ou Databricks)
make traffic           # idealmente já rodado 30 min antes
```
`make monitoring` (scripts/09_monitoring_setup.py) é dual-mode. No OSS o
scheduler embutido do `mlflow server` executa os monitores (~1 min); como
rodam server-side, o judge é servido via AI Gateway nativo (a cadeia
secret→model_definition→endpoint é criada por `banco_agent.gateway_oss`).

**Mostrar:** traces com tag `env=producao`; assessments automáticos aparecendo nos traces — os mesmos judges do desenvolvimento rodando sozinhos em produção, com amostragem para controlar custo:
- `prod_safety` (pré-definido, 100%) · `prod_relevance` (pré-definido, 30%)
- `prod_compliance` (Guidelines em PT, 50%) · `prod_resolucao` (custom LLM judge, 50%)

> No OSS, judges `@scorer` (código custom, ex. o `prod_pii_lgpd` do notebook
> Databricks) não podem ser registrados como monitores — só judges LLM
> (built-in + `make_judge`). A checagem determinística de PII continua no
> `scripts/04_evaluate.py`.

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
src/banco_agent/    agente (config dual-mode, tools, retriever VS, prompts, loop, gateway_oss)
scripts/00..09      um script por bloco da palestra (09 = monitoring dual-mode)
notebooks/          monitoring_setup.py (variante Databricks, com @scorer de PII)
data/banco_docs/    políticas sintéticas do Banco Floripa (PT)
```

Detalhes de convenções e links de docs: `AGENTS.md`.
