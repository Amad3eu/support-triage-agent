from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from support_triage_agent.graph import build_graph
from support_triage_agent.models import Triage
from support_triage_agent.service import TicketService


class FakeModel:
    """Modelo falso: devolve a triagem dada e conta as chamadas, para os testes provarem
    quantas vezes o fluxo chama o LLM."""

    def __init__(self, triage: Triage, draft: str = "Olá! Veja o artigo [KB-101].") -> None:
        self._triage = triage
        self._draft = draft
        self.calls: list[str] = []

    def triage(self, ticket: str) -> Triage:
        self.calls.append("triage")
        return self._triage

    def draft(self, ticket: str, triage: Triage, context: dict[str, Any]) -> str:
        self.calls.append("draft")
        return self._draft


def make_triage(**overrides: Any) -> Triage:
    fields = {"category": "billing", "priority": "low", "confidence": 0.95, "summary": "Segunda via"}
    return Triage(**{**fields, **overrides})


@pytest.fixture
def service_with():
    def build(model: FakeModel) -> TicketService:
        return TicketService(build_graph(model, InMemorySaver()))

    return build
