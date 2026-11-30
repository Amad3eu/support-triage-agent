import re
import unicodedata

from .models import Article, Invoice

# Base de conhecimento e "CRM" de exemplo. Num sistema real, isto seria uma busca no
# banco (ou vetorial); aqui o ponto é o fluxo do agente, não o motor de busca.
ARTICLES: list[Article] = [
    Article(
        id="KB-101",
        title="Segunda via do boleto",
        body="A segunda via sai em Financeiro > Faturas > Baixar boleto. O boleto vencido "
        "pode ser pago até 30 dias depois, com multa de 2%.",
    ),
    Article(
        id="KB-102",
        title="Prazo de compensação do PIX e do boleto",
        body="PIX compensa em minutos. Boleto leva até 2 dias úteis para aparecer como pago.",
    ),
    Article(
        id="KB-201",
        title="Erro 502 ou site fora do ar",
        body="Confira se o domínio aponta para o servidor certo e se o plano está ativo. "
        "Se o erro continuar por mais de 10 minutos, o suporte reinicia o serviço.",
    ),
    Article(
        id="KB-202",
        title="Site lento",
        body="Ative o cache do painel e confira se algum plugin está fazendo muitas consultas.",
    ),
    Article(
        id="KB-301",
        title="Redefinir senha",
        body="Use Esqueci minha senha na tela de login. O link vale por 1 hora.",
    ),
]

INVOICES: dict[str, list[Invoice]] = {
    "c-100": [
        Invoice(id="F-9001", amount_cents=4990, due_date="2026-11-10", status="paid"),
        Invoice(id="F-9002", amount_cents=4990, due_date="2026-12-10", status="open"),
    ],
    "c-200": [
        Invoice(id="F-9101", amount_cents=12990, due_date="2026-11-05", status="overdue"),
    ],
}

STOPWORDS = set(
    "o a os as de do da e em no na um uma meu minha que nao com para por ou se ja esta foi".split()
)


def _words(text: str) -> set[str]:
    plain = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return {word for word in re.findall(r"[a-z0-9]+", plain) if word not in STOPWORDS}


def search_articles(text: str, limit: int = 2) -> list[Article]:
    query = _words(text)
    scored = [(len(query & _words(f"{a.title} {a.body}")), a) for a in ARTICLES]
    return [article for score, article in sorted(scored, key=lambda pair: -pair[0])[:limit] if score > 0]


def invoices_of(customer_id: str) -> list[Invoice]:
    return INVOICES.get(customer_id, [])
