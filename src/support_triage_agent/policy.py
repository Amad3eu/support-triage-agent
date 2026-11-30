from typing import Any

from .models import Triage

CONFIDENCE_FLOOR = 0.7


def review_reasons(triage: Triage, context: dict[str, Any]) -> list[str]:
    """Quando uma pessoa revisa a resposta antes de ela sair.

    A regra mora no código, não no prompt: o modelo classifica, mas quem decide o que
    pode sair sem revisão é uma função que dá para ler, testar e auditar.
    """
    reasons = []
    if triage.priority == "urgent":
        reasons.append("urgent priority")
    if triage.confidence < CONFIDENCE_FLOOR:
        reasons.append(f"confidence {triage.confidence:.2f} below {CONFIDENCE_FLOOR}")
    if triage.category == "technical" and not context.get("articles"):
        reasons.append("technical ticket without a knowledge base article")
    if any(invoice["status"] == "overdue" for invoice in context.get("invoices", [])):
        reasons.append("customer has an overdue invoice")
    return reasons
