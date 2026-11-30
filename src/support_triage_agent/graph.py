from typing import Any, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .knowledge import invoices_of, search_articles
from .llm import SupportModel
from .models import ReviewDecision, Triage
from .policy import review_reasons


class TicketState(TypedDict, total=False):
    customer_id: str
    text: str
    # O estado guarda dicts, não objetos Pydantic: o checkpointer serializa tipos simples
    # sem precisar liberar classes do projeto na desserialização.
    triage: dict[str, Any]
    context: dict[str, Any]
    draft: str
    review_reasons: list[str]
    reply: str | None
    status: Literal["sent", "rejected"]
    reviewed_by: Literal["policy", "human"]


# Para onde cada categoria vai depois da triagem. "other" não busca contexto nenhum.
ROUTES = {"billing": "load_invoices", "technical": "search_articles", "account": "search_articles"}


def build_graph(model: SupportModel, checkpointer: BaseCheckpointSaver):
    """Fluxo fixo onde dá, LLM só onde precisa: o modelo classifica e escreve; buscar
    contexto, decidir a revisão e aplicar a decisão humana é código."""

    def classify(state: TicketState) -> TicketState:
        return {"triage": model.triage(state["text"]).model_dump()}

    def route(state: TicketState) -> str:
        return ROUTES.get(state["triage"]["category"], "draft")

    def load_invoices(state: TicketState) -> TicketState:
        return {
            "context": {
                "articles": [a.model_dump() for a in search_articles(state["text"])],
                "invoices": [i.model_dump() for i in invoices_of(state["customer_id"])],
            }
        }

    def find_articles(state: TicketState) -> TicketState:
        return {"context": {"articles": [a.model_dump() for a in search_articles(state["text"])]}}

    def draft(state: TicketState) -> TicketState:
        triage = Triage.model_validate(state["triage"])
        return {"draft": model.draft(state["text"], triage, state.get("context", {}))}

    def review(state: TicketState) -> TicketState:
        # O LangGraph retoma um interrupt rodando o nó de novo desde o começo. Por isso
        # este nó não chama o LLM nem tem efeito colateral antes do interrupt: rodar duas
        # vezes dá o mesmo resultado.
        triage = Triage.model_validate(state["triage"])
        reasons = review_reasons(triage, state.get("context", {}))
        if not reasons:
            return {"review_reasons": [], "reply": state["draft"], "status": "sent", "reviewed_by": "policy"}

        decision = ReviewDecision.model_validate(interrupt({"reasons": reasons, "draft": state["draft"]}))
        replies = {"approve": state["draft"], "edit": decision.reply, "reject": None}
        return {
            "review_reasons": reasons,
            "reply": replies[decision.action],
            "status": "rejected" if decision.action == "reject" else "sent",
            "reviewed_by": "human",
        }

    graph = StateGraph(TicketState)
    graph.add_node("classify", classify)
    graph.add_node("load_invoices", load_invoices)
    graph.add_node("search_articles", find_articles)
    graph.add_node("draft", draft)
    graph.add_node("review", review)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", route, ["load_invoices", "search_articles", "draft"])
    graph.add_edge("load_invoices", "draft")
    graph.add_edge("search_articles", "draft")
    graph.add_edge("draft", "review")
    graph.add_edge("review", END)
    return graph.compile(checkpointer=checkpointer)
