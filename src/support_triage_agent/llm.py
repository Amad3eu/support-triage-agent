import json
import os
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from .models import Triage


class SupportModel(Protocol):
    """As duas tarefas que pedem um LLM. O resto do fluxo é código comum, e os testes
    trocam esta interface por um modelo falso."""

    def triage(self, ticket: str) -> Triage: ...

    def draft(self, ticket: str, triage: Triage, context: dict[str, Any]) -> str: ...


TRIAGE_PROMPT = (
    "Você faz a triagem de chamados de suporte de uma empresa de hospedagem de sites. "
    "Classifique o chamado. Seja honesto na confiança: chamado ambíguo tem confiança baixa."
)

DRAFT_PROMPT = (
    "Você escreve a resposta ao cliente em português, curta e cordial. Use só os artigos e "
    "faturas do contexto, citando o id do artigo entre colchetes, por exemplo [KB-101]. "
    "Se o contexto não responde, diga que um especialista vai assumir o chamado. "
    "Nunca invente prazo, valor ou procedimento."
)


class ChatSupportModel:
    def __init__(self, chat: BaseChatModel) -> None:
        self._chat = chat

    def triage(self, ticket: str) -> Triage:
        # Montado na hora, não no construtor: um modelo sem suporte a saída estruturada
        # ainda serve para escrever a resposta.
        structured = self._chat.with_structured_output(Triage)
        result = structured.invoke([("system", TRIAGE_PROMPT), ("human", ticket)])
        return Triage.model_validate(result)

    def draft(self, ticket: str, triage: Triage, context: dict[str, Any]) -> str:
        context_text = json.dumps(context, ensure_ascii=False)
        message = self._chat.invoke(
            [
                ("system", DRAFT_PROMPT),
                ("human", f"Chamado: {ticket}\nResumo: {triage.summary}\nContexto: {context_text}"),
            ]
        )
        return str(message.content)


def model_from_env() -> ChatSupportModel:
    # Qualquer endpoint compatível com a API da OpenAI: OpenAI, OpenRouter, Ollama, vLLM.
    return ChatSupportModel(
        ChatOpenAI(
            base_url=os.environ["LLM_BASE_URL"],
            api_key=os.environ.get("LLM_API_KEY") or "not-needed",
            model=os.environ["LLM_MODEL"],
            temperature=0,
        )
    )
