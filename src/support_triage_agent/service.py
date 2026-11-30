import uuid
from typing import Any, Literal

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot
from pydantic import BaseModel

from .models import ReviewDecision, TicketIn


class NodeMetric(BaseModel):
    node: str
    latency_ms: int
    input_tokens: int
    output_tokens: int


class TicketView(BaseModel):
    id: str
    status: Literal["awaiting_review", "sent", "rejected"]
    triage: dict[str, Any]
    draft: str
    reply: str | None
    review_reasons: list[str]
    reviewed_by: Literal["policy", "human"] | None
    articles: list[str]
    metrics: list[NodeMetric]


class TicketService:
    """Cada chamado é uma thread do LangGraph: o checkpointer guarda o estado, inclusive
    a pausa da revisão humana, e o id do chamado é o thread_id."""

    def __init__(self, graph: CompiledStateGraph) -> None:
        self._graph = graph

    def open(self, ticket: TicketIn) -> TicketView:
        ticket_id = str(uuid.uuid4())
        self._graph.invoke(ticket.model_dump(), self._config(ticket_id))
        return self._view(ticket_id, self._graph.get_state(self._config(ticket_id)))

    def get(self, ticket_id: str) -> TicketView | None:
        snapshot = self._graph.get_state(self._config(ticket_id))
        # Só aparece o chamado que terminou ou parou na revisão. Um que ainda está rodando,
        # ou que parou porque o provedor caiu, ainda não tem resposta para mostrar.
        if not snapshot.values or not (snapshot.interrupts or "status" in snapshot.values):
            return None
        return self._view(ticket_id, snapshot)

    # shortcut: duas revisões do mesmo chamado ao mesmo tempo podem retomar as duas; com
    # mais de um processo, travar por chamado (advisory lock no Postgres ou lock no Redis).
    def review(
        self, ticket_id: str, decision: ReviewDecision
    ) -> TicketView | Literal["not_found", "not_awaiting_review"]:
        config = self._config(ticket_id)
        snapshot = self._graph.get_state(config)
        if not snapshot.values:
            return "not_found"
        if not snapshot.interrupts:
            return "not_awaiting_review"
        self._graph.invoke(Command(resume=decision.model_dump()), config)
        return self._view(ticket_id, self._graph.get_state(config))

    @staticmethod
    def _config(ticket_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": ticket_id}}

    @staticmethod
    def _view(ticket_id: str, snapshot: StateSnapshot) -> TicketView:
        values = snapshot.values
        waiting = snapshot.interrupts[0].value if snapshot.interrupts else None
        return TicketView(
            id=ticket_id,
            status="awaiting_review" if waiting else values["status"],
            triage=values["triage"],
            draft=values["draft"],
            reply=None if waiting else values.get("reply"),
            review_reasons=waiting["reasons"] if waiting else values.get("review_reasons", []),
            reviewed_by=None if waiting else values.get("reviewed_by"),
            articles=[article["id"] for article in values.get("context", {}).get("articles", [])],
            metrics=values.get("metrics", []),
        )
