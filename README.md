# Governança de IA Generativa na Prática
### Como o MLflow garante Compliance e Rastreabilidade — TDC Floripa

Cenário: um agente de atendimento do fictício **Banco Floripa** (LangChain + tools + RAG com Databricks Vector Search), instrumentado com **todo o leque GenAI do MLflow**: tracing, prompt registry, evaluation datasets, judges, feedback humano, monitoramento de produção e versionamento.

O mesmo código também roda com MLflow open source local (`MLFLOW_MODE=local` + `make local-ui`) e também com o MLflow gerenciado no Databricks** (`MLFLOW_MODE=databricks`, default) – a API é a mesma e a governança vai junto para onde o código for.

---

## Setup

```bash
# 1. Dependências
uv sync

# 2. Credenciais (OAuth via browser, uma vez)
databricks auth login --host <url> --profile <nome>

# 3. Config (preencha MLFLOW_TRACING_SQL_WAREHOUSE_ID com um warehouse do
#    workspace — obrigatório porque os traces ficam em tabelas UC)
cp .env.example .env

# 4. Cria catálogo e schema UC, tabela de docs, Vector Search index,
#    experimento e monitoring scorers
make setup
```

Para OSS:
- **Terminal A:** `make local-ui` (servidor MLflow OSS em http://localhost:5000)
- **Terminal B:** roda os scripts do roteiro guiado.

---

## Roteiro guiado

GenAI sem governança = caixa fechada: ninguém sabe qual prompt/modelo/código gerou qual resposta, não há métrica de qualidade, nem trilha de auditoria. LGPD, BACEN e o AI Act cobram exatamente isso.

### 1. Tracing (rastreabilidade total)
```bash
make tracing
```
**Observe na aba Traces do experiment:**
- Árvore de spans: `AGENT → LLM → TOOL (cotação) → RETRIEVER (Vector Search)`
- Inputs/outputs, tokens e latência de **cada passo** — rastreabilidade total
- Filtro por usuário (`cliente-ana`) e sessão (`sessao-001`) — duas perguntas da mesma conversa agrupadas

### 2. Prompt Registry
```bash
make prompts
```
**Observe:**
- No terminal: a mesma pergunta arriscada ("garante a aprovação do empréstimo?") com prompt v1 (promete!) vs v2 (compliance)
- Na UI (aba Prompts): versões com commit message, diff entre v1 e v2, alias `production` apontando para v2 — deploy de prompt vira operação auditável, com rollback

> Nota: no Databricks o prompt vira um asset do Unity Catalog com ACLs e lineage; cada ensaio adiciona novas versões (e isso é parte do histórico de auditoria).

### 3. Evaluation Dataset governado
```bash
make dataset
```
**Observe:**
- Casos de teste curados em PT com `expectations` (fatos esperados + guidelines por linha)
- Traces reais promovidos a casos de regressão (`merge_records(traces)`)
- **Databricks:** a tabela no Catalog Explorer — ACLs, lineage, versões (governança do próprio dado de avaliação)

### 4. Juízes de IA
```bash
make evaluate
```
**Observe as 4 famílias (17 scorers):**
1. **Pré-definidos (10):** Correctness, RelevanceToQuery, Safety, Completeness, Fluency + RAG (RetrievalGroundedness/Relevance/Sufficiency, que leem o span RETRIEVER) + tool-calling (ToolCallCorrectness/ToolCallEfficiency, que auditam as decisões de ferramenta do agente no trace)
2. **Guidelines (2):** regras de compliance em linguagem natural (PT) — globais (`Guidelines`) e por linha do dataset (`ExpectationsGuidelines`)
3. **Custom LLM judges (2, `make_judge`):** `resolucao_cliente` (categórico: resolvido/parcial/não resolvido) e `sem_promessa_indevida` (booleano → vira métrica de gate)
4. **Determinísticos (4, `@scorer`):** vazamento de PII/LGPD (regex), idioma, comportamento do agente (usou o retriever?), SLO de latência — exatos, baratos, auditáveis
- Comparar **v1 vs v2** lado a lado na UI: a regressão de compliance é pega pelos judges → isso é um **quality gate** para CI/CD de prompts/agentes
- Abrir o **rationale** das falhas de `expectations_guidelines` — o judge explica, em texto, exatamente qual regra de compliance a resposta violou (ex.: faltou "rentabilidade passada não garante rentabilidade futura")

### 5. Feedback humano e revisão em escala
```bash
make feedback
make labeling
```
**Observe:**
- Assessments no trace com autor identificado (auditável) + expectativa (ground truth) anexada
- **Label schemas** customizados: categoria de resolução, nota de compliance (1–5) e resposta ideal (expectation)
- **Review App** (URL impressa pelo script): especialista de negócio rotula traces reais **sem código**; cada label vira assessment no trace; "resposta_ideal" alimenta o dataset de avaliação — fecha o ciclo de melhoria contínua

### 6. Monitoramento de produção
```bash
make traffic
```
**Observe:** traces com tag `env=producao`; assessments automáticos aparecendo nos traces — os mesmos judges do desenvolvimento rodando sozinhos em produção, com amostragem para controlar custo:
- `prod_safety` (pré-definido, 100%) · `prod_relevance` (pré-definido, 30%)
- `prod_compliance` (Guidelines em PT, 50%) · `prod_resolucao` (custom LLM judge, 50%)

> No OSS, custom code judges não podem ser registrados como monitores.

### 7. Versionamento do app
```bash
make versions
```
**Observe:** LoggedModel amarrando commit + endpoint + prompt; traces vinculados à versão. Auditoria completa: *resposta → trace → versão do código → prompt → modelo*.

### 8. "E tem mais" (slides)
- **AI Gateway** (MLflow OSS): credenciais centralizadas, quotas e roteamento multi-provider
- **Review App / labeling sessions** no Databricks
- **optimize_prompts** (GEPA): otimização automática de prompts guiada pelos judges
- Deploy gerenciado: Agent Framework + Model Serving

---

## Estrutura

```
src/banco_agent/    agente (config dual-mode, tools, retriever VS, prompts, loop, gateway_oss)
data/banco_docs/    políticas sintéticas do Banco Floripa (PT)
scripts/            um script por bloco da roteiro guiado
```

Detalhes de convenções e links de docs: `AGENTS.md`.
