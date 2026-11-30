"""Avaliação da triagem contra um conjunto rotulado.

Uso: uv run python -m support_triage_agent.evals evals/dataset.jsonl
Precisa de LLM_BASE_URL e LLM_MODEL. Sai com código 1 se a acurácia de categoria ficar
abaixo do piso, para servir de portão numa troca de modelo ou de prompt.
"""

import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .llm import SupportModel, model_from_env
from .models import Triage

CATEGORY_ACCURACY_FLOOR = 0.8


@dataclass(frozen=True)
class Case:
    text: str
    category: str
    priority: str


@dataclass
class Report:
    total: int
    category_accuracy: float
    priority_accuracy: float
    # (esperado, previsto) -> quantas vezes; mostra para onde o modelo erra, não só quanto.
    category_confusion: Counter[tuple[str, str]] = field(default_factory=Counter)
    misses: list[dict[str, str]] = field(default_factory=list)


def load_cases(path: Path) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Case(**json.loads(line)) for line in lines if line.strip()]


def score(cases: list[Case], predictions: list[Triage]) -> Report:
    if not cases or len(cases) != len(predictions):
        raise ValueError("need one prediction per case")
    report = Report(total=len(cases), category_accuracy=0, priority_accuracy=0)
    category_hits = priority_hits = 0
    for case, predicted in zip(cases, predictions, strict=True):
        category_hits += case.category == predicted.category
        priority_hits += case.priority == predicted.priority
        if case.category != predicted.category:
            report.category_confusion[(case.category, predicted.category)] += 1
            report.misses.append({"text": case.text, "expected": case.category, "got": predicted.category})
    report.category_accuracy = category_hits / len(cases)
    report.priority_accuracy = priority_hits / len(cases)
    return report


def evaluate(model: SupportModel, cases: list[Case]) -> Report:
    return score(cases, [model.triage(case.text) for case in cases])


def main(argv: list[str]) -> int:
    cases = load_cases(Path(argv[1] if len(argv) > 1 else "evals/dataset.jsonl"))
    report = evaluate(model_from_env(), cases)
    print(f"cases: {report.total}")
    print(f"category accuracy: {report.category_accuracy:.0%} (floor {CATEGORY_ACCURACY_FLOOR:.0%})")
    print(f"priority accuracy: {report.priority_accuracy:.0%}")
    for (expected, got), count in report.category_confusion.most_common():
        print(f"  {expected} -> {got}: {count}")
    return 0 if report.category_accuracy >= CATEGORY_ACCURACY_FLOOR else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
