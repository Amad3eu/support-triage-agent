import sqlite3

import pytest
from conftest import FakeModel, make_triage
from langgraph.checkpoint.sqlite import SqliteSaver

from support_triage_agent.graph import build_graph
from support_triage_agent.models import ReviewDecision, TicketIn
from support_triage_agent.service import TicketService


def service_on(path: str, model: FakeModel) -> TicketService:
    return TicketService(build_graph(model, SqliteSaver(sqlite3.connect(path, check_same_thread=False))))


def test_a_ticket_waiting_for_review_survives_a_restart(tmp_path):
    database = str(tmp_path / "tickets.db")
    paused = service_on(database, FakeModel(make_triage(priority="urgent"))).open(
        TicketIn(customer_id="c-100", text="Site fora do ar")
    )

    # Processo novo, conexão nova, mesmo arquivo: a pausa continua lá.
    restarted = service_on(database, FakeModel(make_triage()))
    resumed = restarted.review(paused.id, ReviewDecision(action="approve"))

    assert paused.status == "awaiting_review"
    assert resumed.status == "sent"
    assert resumed.reply == paused.draft


def test_a_ticket_that_failed_midway_is_not_shown(tmp_path):
    class BrokenModel(FakeModel):
        def draft(self, ticket, triage, context):
            raise RuntimeError("provider down")

    database = str(tmp_path / "tickets.db")
    service = service_on(database, BrokenModel(make_triage()))
    with pytest.raises(RuntimeError):
        service.open(TicketIn(customer_id="c-100", text="Segunda via"))
    # O id não volta para quem chamou (a requisição falhou); ele só existe no banco.
    thread_id = sqlite3.connect(database).execute("select thread_id from checkpoints").fetchone()[0]

    assert service.get(thread_id) is None
