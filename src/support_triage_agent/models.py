from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

Category = Literal["billing", "technical", "account", "other"]
Priority = Literal["low", "medium", "high", "urgent"]


class Triage(BaseModel):
    """O que o modelo devolve na classificação. As descrições dos campos vão para o
    JSON Schema que o modelo lê, então elas são parte do prompt."""

    category: Category = Field(
        description="billing: boleto, PIX, fatura, cobrança. technical: erro, site fora do ar, "
        "lentidão. account: senha, login, dados cadastrais. other: o resto."
    )
    priority: Priority = Field(
        description="urgent só quando o cliente está parado agora (site fora do ar, sem acesso)."
    )
    confidence: float = Field(ge=0, le=1, description="Confiança na categoria, de 0 a 1.")
    summary: str = Field(max_length=200, description="Uma frase com o pedido do cliente.")


class Article(BaseModel):
    id: str
    title: str
    body: str


class Invoice(BaseModel):
    id: str
    amount_cents: int
    due_date: str
    status: Literal["paid", "open", "overdue"]


class TicketIn(BaseModel):
    customer_id: str = Field(min_length=1)
    text: str = Field(min_length=1, max_length=4000)


class ReviewDecision(BaseModel):
    action: Literal["approve", "edit", "reject"]
    reply: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def edit_needs_reply(self) -> Self:
        if self.action == "edit" and self.reply is None:
            raise ValueError("an edit needs the new reply")
        return self
