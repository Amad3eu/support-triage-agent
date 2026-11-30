from conftest import FakeModel, make_triage

from support_triage_agent.models import ReviewDecision, TicketIn


def test_confident_billing_ticket_is_answered_without_review(service_with):
    model = FakeModel(make_triage())
    service = service_with(model)

    view = service.open(TicketIn(customer_id="c-100", text="Preciso da segunda via do boleto"))

    assert view.status == "sent"
    assert view.reviewed_by == "policy"
    assert view.reply == view.draft
    assert view.articles[0] == "KB-101"
    assert model.calls == ["triage", "draft"]


def test_urgent_ticket_waits_for_a_person_and_resumes_without_calling_the_model_again(service_with):
    model = FakeModel(make_triage(category="technical", priority="urgent"))
    service = service_with(model)

    paused = service.open(TicketIn(customer_id="c-100", text="Site fora do ar, erro 502"))
    resumed = service.review(paused.id, ReviewDecision(action="approve"))

    assert paused.status == "awaiting_review"
    assert paused.reply is None
    assert paused.review_reasons == ["urgent priority"]
    assert resumed.status == "sent"
    assert resumed.reviewed_by == "human"
    assert resumed.reply == paused.draft
    # O nó de revisão roda de novo na retomada; o LLM não.
    assert model.calls == ["triage", "draft"]


def test_reviewer_can_edit_or_reject_the_reply(service_with):
    edited_service = service_with(FakeModel(make_triage(confidence=0.4)))
    edited = edited_service.open(TicketIn(customer_id="c-100", text="Boleto?"))
    edited = edited_service.review(edited.id, ReviewDecision(action="edit", reply="Texto revisado."))

    rejected_service = service_with(FakeModel(make_triage(confidence=0.4)))
    rejected = rejected_service.open(TicketIn(customer_id="c-100", text="Boleto?"))
    rejected = rejected_service.review(rejected.id, ReviewDecision(action="reject"))

    assert (edited.status, edited.reply) == ("sent", "Texto revisado.")
    assert (rejected.status, rejected.reply) == ("rejected", None)


def test_policy_sends_to_review_for_each_risky_case(service_with):
    overdue = service_with(FakeModel(make_triage())).open(
        TicketIn(customer_id="c-200", text="Segunda via do boleto")
    )
    no_article = service_with(FakeModel(make_triage(category="technical"))).open(
        TicketIn(customer_id="c-100", text="A impressora do escritório parou")
    )
    unsure = service_with(FakeModel(make_triage(confidence=0.5))).open(
        TicketIn(customer_id="c-100", text="Segunda via do boleto")
    )

    assert overdue.review_reasons == ["customer has an overdue invoice"]
    assert no_article.review_reasons == ["technical ticket without a knowledge base article"]
    assert unsure.review_reasons == ["confidence 0.50 below 0.7"]


def test_routes_by_category(service_with):
    other = service_with(FakeModel(make_triage(category="other"))).open(
        TicketIn(customer_id="c-100", text="Segunda via do boleto")
    )
    account = service_with(FakeModel(make_triage(category="account"))).open(
        TicketIn(customer_id="c-100", text="Esqueci minha senha")
    )

    assert other.articles == []
    assert account.articles == ["KB-301"]


def test_review_answers_for_unknown_and_finished_tickets(service_with):
    service = service_with(FakeModel(make_triage()))
    finished = service.open(TicketIn(customer_id="c-100", text="Segunda via do boleto"))

    assert service.review("does-not-exist", ReviewDecision(action="approve")) == "not_found"
    assert service.review(finished.id, ReviewDecision(action="approve")) == "not_awaiting_review"
