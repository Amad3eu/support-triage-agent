import logging
import os
import sqlite3

import openai
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.state import CompiledStateGraph

from .graph import build_graph
from .llm import model_from_env
from .models import ReviewDecision, TicketIn
from .service import TicketService, TicketView


def create_app(graph: CompiledStateGraph | None = None) -> FastAPI:
    if graph is None:
        # Sem isto, as linhas de métrica dos nós (nível INFO) não aparecem ao lado do log do uvicorn.
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
        # SQLite basta para uma instância só; com várias, trocar por PostgresSaver.
        connection = sqlite3.connect(os.environ.get("DATABASE_PATH", "tickets.db"), check_same_thread=False)
        graph = build_graph(model_from_env(), SqliteSaver(connection))
    service = TicketService(graph)
    app = FastAPI(title="Support Triage Agent")

    @app.exception_handler(openai.APIError)
    def model_unavailable(_: Request, error: openai.APIError) -> JSONResponse:
        # O chamado fica salvo no último passo que terminou; o erro do provedor vira 502,
        # não 500, porque o defeito não é desta API.
        return JSONResponse(status_code=502, content={"detail": f"model unavailable: {error.message}"})

    @app.post("/tickets")
    def open_ticket(ticket: TicketIn) -> TicketView:
        return service.open(ticket)

    @app.get("/tickets/{ticket_id}")
    def get_ticket(ticket_id: str) -> TicketView:
        view = service.get(ticket_id)
        if view is None:
            raise HTTPException(status_code=404, detail="ticket not found")
        return view

    @app.post("/tickets/{ticket_id}/review")
    def review_ticket(ticket_id: str, decision: ReviewDecision) -> TicketView:
        result = service.review(ticket_id, decision)
        if result == "not_found":
            raise HTTPException(status_code=404, detail="ticket not found")
        if result == "not_awaiting_review":
            raise HTTPException(status_code=409, detail="ticket is not waiting for review")
        return result

    return app
