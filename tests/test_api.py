import httpx
import openai
from conftest import FakeModel, make_triage
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from support_triage_agent.api import create_app
from support_triage_agent.graph import build_graph


def client_for(model: FakeModel) -> TestClient:
    return TestClient(create_app(build_graph(model, InMemorySaver())))


def test_review_flow_over_http():
    client = client_for(FakeModel(make_triage(priority="urgent")))

    opened = client.post("/tickets", json={"customer_id": "c-100", "text": "Site fora do ar"})
    ticket_id = opened.json()["id"]
    edit_without_text = client.post(f"/tickets/{ticket_id}/review", json={"action": "edit"})
    approved = client.post(f"/tickets/{ticket_id}/review", json={"action": "approve"})
    again = client.post(f"/tickets/{ticket_id}/review", json={"action": "approve"})

    assert opened.json()["status"] == "awaiting_review"
    assert edit_without_text.status_code == 422
    assert approved.json()["status"] == "sent"
    assert again.status_code == 409
    assert client.get(f"/tickets/{ticket_id}").json()["reviewed_by"] == "human"


def test_provider_failure_answers_502():
    class DownModel(FakeModel):
        def triage(self, ticket):
            raise openai.APIConnectionError(
                request=httpx.Request("POST", "http://llm.test/v1/chat/completions")
            )

    response = client_for(DownModel(make_triage())).post(
        "/tickets", json={"customer_id": "c-100", "text": "Segunda via"}
    )

    assert response.status_code == 502
    assert response.json()["detail"].startswith("model unavailable")


def test_validation_and_unknown_ticket():
    client = client_for(FakeModel(make_triage()))

    assert client.post("/tickets", json={"customer_id": "c-100", "text": ""}).status_code == 422
    assert client.get("/tickets/nope").status_code == 404
    assert client.post("/tickets/nope/review", json={"action": "approve"}).status_code == 404
