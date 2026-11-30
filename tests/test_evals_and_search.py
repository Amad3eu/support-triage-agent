from pathlib import Path

import pytest
from conftest import FakeModel, make_triage

from support_triage_agent.evals import Case, evaluate, load_cases, score
from support_triage_agent.knowledge import search_articles


def test_score_reports_accuracy_and_where_the_model_misses():
    cases = [Case("a", "billing", "low"), Case("b", "technical", "urgent"), Case("c", "account", "low")]
    predictions = [
        make_triage(category="billing", priority="low"),
        make_triage(category="billing", priority="urgent"),
        make_triage(category="account", priority="medium"),
    ]

    report = score(cases, predictions)

    assert report.category_accuracy == pytest.approx(2 / 3)
    assert report.priority_accuracy == pytest.approx(2 / 3)
    assert report.category_confusion == {("technical", "billing"): 1}
    assert report.misses == [{"text": "b", "expected": "technical", "got": "billing"}]


def test_score_refuses_mismatched_lists():
    with pytest.raises(ValueError):
        score([Case("a", "billing", "low")], [])


def test_dataset_loads_and_runs_through_a_model():
    cases = load_cases(Path("evals/dataset.jsonl"))

    report = evaluate(FakeModel(make_triage(category="billing")), cases)

    assert report.total == len(cases) == 16
    assert {case.category for case in cases} == {"billing", "technical", "account", "other"}
    assert report.category_accuracy == pytest.approx(5 / 16)


def test_search_ignores_accents_and_returns_nothing_when_nothing_matches():
    assert search_articles("segunda via do boleto vencido")[0].id == "KB-101"
    assert search_articles("Não sei minha SENHA")[0].id == "KB-301"
    assert search_articles("receita de pão de queijo") == []
