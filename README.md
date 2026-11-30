# Support Triage Agent

Agente de triagem de chamados de suporte em Python, com LangGraph e FastAPI. Ele classifica o chamado, busca o contexto certo, escreve a resposta e, quando o caso pede, para e espera uma pessoa revisar antes de a resposta sair.

## O fluxo

```mermaid
flowchart LR
    A[classify] -->|billing| B[load_invoices]
    A -->|technical, account| C[search_articles]
    A -->|other| D[draft]
    B --> D
    C --> D
    D --> E{review}
    E -->|política aprova| F[enviado]
    E -->|precisa de revisão| G[pausa: pessoa aprova, edita ou recusa]
```

1. **classify:** o LLM devolve a triagem como saída estruturada (Pydantic): categoria, prioridade, confiança e resumo.
2. **Roteamento por categoria:** cobrança busca as faturas do cliente e os artigos; técnico e conta buscam só artigos; o resto vai direto para a resposta.
3. **draft:** o LLM escreve a resposta usando só o contexto e cita o artigo, por exemplo `[KB-101]`.
4. **review:** uma política em código decide se a resposta sai direto. Se não sair, o grafo pausa com `interrupt()` e o chamado espera `POST /tickets/{id}/review`.

## Decisões

- **O LLM entra só onde precisa.** Classificar e escrever pedem modelo. Buscar contexto, decidir a revisão e aplicar a decisão humana é código comum, que dá para testar sem modelo.
- **A política de revisão é código, não prompt.** Vai para revisão quem tem prioridade urgente, confiança abaixo de 0,7, chamado técnico sem artigo na base ou fatura vencida. Mudar a regra é mudar uma função testada, não torcer para o modelo obedecer.
- **A retomada não chama o modelo de novo.** O LangGraph retoma um `interrupt` rodando o nó outra vez desde o começo. Por isso o nó de revisão não chama o LLM nem tem efeito colateral antes da pausa, e um teste conta as chamadas ao modelo para garantir isso.
- **Cada chamado é uma thread do checkpointer.** O estado, inclusive a pausa, fica no SQLite e sobrevive a reinício: um teste abre o chamado, cria outro processo com uma conexão nova ao mesmo arquivo e conclui a revisão.
- **Provedor fora do ar vira 502.** O chamado fica salvo no último passo concluído e não aparece pela metade em `GET /tickets/{id}`.

## Observabilidade

Cada nó do grafo é medido: tempo em milissegundos e tokens de entrada e saída, somados a partir do que o modelo de chat reporta (vale para qualquer provedor do LangChain). As medidas aparecem em `metrics` na resposta da API e numa linha de log por nó:

```text
INFO support_triage_agent node=draft ticket=7d41... latency_ms=840 input_tokens=412 output_tokens=96
```

O nó que pausa para revisão é medido uma vez só, na retomada, e um teste confere isso.

## Avaliação

`evals/dataset.jsonl` tem 16 chamados rotulados (categoria e prioridade). O avaliador mede a acurácia, mostra para onde o modelo erra (matriz de confusão das categorias) e sai com código 1 se a acurácia de categoria ficar abaixo de 80%, para servir de portão numa troca de modelo ou de prompt.

```bash
uv run python -m support_triage_agent.evals evals/dataset.jsonl
```

Precisa de um modelo configurado no `.env`. A pontuação em si tem teste próprio, sem modelo.

## Rodar

```bash
uv sync
cp .env.example .env      # LLM_BASE_URL, LLM_MODEL e LLM_API_KEY
uv run uvicorn support_triage_agent.api:create_app --factory --reload
```

A documentação interativa fica em `http://localhost:8000/docs`.

```bash
curl -s localhost:8000/tickets -H 'content-type: application/json' \
  -d '{"customer_id": "c-200", "text": "Preciso da segunda via do boleto"}'

curl -s localhost:8000/tickets/<id>/review -H 'content-type: application/json' \
  -d '{"action": "edit", "reply": "Olá! A segunda via está em Financeiro > Faturas."}'
```

O provedor é qualquer endpoint compatível com a API da OpenAI (OpenAI, OpenRouter, Ollama), pelo `langchain-openai`.

### Com Docker

```bash
cp .env.example .env      # LLM_BASE_URL, LLM_MODEL e LLM_API_KEY
docker compose up --build
```

A imagem roda sem root e guarda o estado dos chamados no volume `/data`, então a pausa de uma revisão sobrevive a recriar o contêiner.

## Testes

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Os testes trocam o LLM por um modelo falso que conta as chamadas e usam o checkpointer em memória, ou o SQLite num arquivo temporário no teste de reinício. A CI roda lint, formatação e testes.

## Stack

Python 3.14, LangGraph (grafo de estado, roteamento condicional, `interrupt` e checkpointer SQLite), LangChain (saída estruturada), FastAPI, Pydantic, pytest, ruff e uv.

## Licença

MIT
