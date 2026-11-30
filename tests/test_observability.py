import logging

from conftest import FakeModel, make_triage
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from support_triage_agent.llm import ChatSupportModel
from support_triage_agent.models import ReviewDecision, TicketIn


def test_each_node_is_measured_once_even_across_a_pause(service_with):
    service = service_with(FakeModel(make_triage(category="technical", priority="urgent")))

    paused = service.open(TicketIn(customer_id="c-100", text="Site fora do ar, erro 502"))
    resumed = service.review(paused.id, ReviewDecision(action="approve"))

    assert [metric.node for metric in paused.metrics] == ["classify", "search_articles", "draft"]
    assert [metric.node for metric in resumed.metrics] == ["classify", "search_articles", "draft", "review"]


def test_tokens_reported_by_the_chat_model_reach_the_metrics_and_the_log(service_with, caplog):
    reply = AIMessage(
        content="Olá! A segunda via está em Financeiro > Faturas [KB-101].",
        usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
        response_metadata={"model_name": "fake-model"},
    )

    class DraftsWithChatModel(FakeModel):
        """Triagem falsa, mas a resposta passa pelo caminho real do LangChain."""

        def draft(self, ticket, triage, context):
            return ChatSupportModel(GenericFakeChatModel(messages=iter([reply]))).draft(
                ticket, triage, context
            )

    with caplog.at_level(logging.INFO, logger="support_triage_agent"):
        view = service_with(DraftsWithChatModel(make_triage())).open(
            TicketIn(customer_id="c-100", text="Segunda via do boleto")
        )

    draft_metric = next(metric for metric in view.metrics if metric.node == "draft")
    assert (draft_metric.input_tokens, draft_metric.output_tokens) == (120, 30)
    assert view.draft == reply.content
    assert f"node=draft ticket={view.id}" in caplog.text
    assert "input_tokens=120 output_tokens=30" in caplog.text
