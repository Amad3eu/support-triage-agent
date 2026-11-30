import logging
import operator
import time
from collections.abc import Callable
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.runnables import RunnableConfig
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
    # Uma entrada por nó executado. O reducer junta as listas em vez de sobrescrever.
    metrics: Annotated[list[dict[str, Any]], operator.add]


# Para onde cada categoria vai depois da triagem. "other" não busca contexto nenhum.
ROUTES = {"billing": "load_invoices", "technical": "search_articles", "account": "search_articles"}

logger = logging.getLogger("support_triage_agent")

Node = Callable[[TicketState], TicketState]


def observed(name: str, node: Node) -> Callable[[TicketState, RunnableConfig], TicketState]:
    """Mede o tempo e os tokens de cada nó e registra no log com o id do chamado.

    O nó que para num interrupt não é medido nessa passada: ele roda de novo na retomada
    e é medido lá, uma vez só.
    """

    def run(state: TicketState, config: RunnableConfig) -> TicketState:
        started = time.perf_counter()
        # Soma o uso que os modelos de chat reportam durante o nó, qualquer que seja o provedor.
        with get_usage_metadata_callback() as usage:
            update = node(state)
        metric = {
            "node": name,
            "latency_ms": round((time.perf_counter() - started) * 1000),
            "input_tokens": sum(item["input_tokens"] for item in usage.usage_metadata.values()),
            "output_tokens": sum(item["output_tokens"] for item in usage.usage_metadata.values()),
        }
        logger.info(
            "node=%s ticket=%s latency_ms=%d input_tokens=%d output_tokens=%d",
            name,
            config.get("configurable", {}).get("thread_id"),
            metric["latency_ms"],
            metric["input_tokens"],
            metric["output_tokens"],
        )
        return {**update, "metrics": [metric]}

    return run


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
    graph.add_node("classify", observed("classify", classify))
    graph.add_node("load_invoices", observed("load_invoices", load_invoices))
    graph.add_node("search_articles", observed("search_articles", find_articles))
    graph.add_node("draft", observed("draft", draft))
    graph.add_node("review", observed("review", review))
    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", route, ["load_invoices", "search_articles", "draft"])
    graph.add_edge("load_invoices", "draft")
    graph.add_edge("search_articles", "draft")
    graph.add_edge("draft", "review")
    graph.add_edge("review", END)
    return graph.compile(checkpointer=checkpointer)
