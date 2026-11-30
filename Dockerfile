FROM python:3.14-slim

# uv na mesma versão do uv.lock, copiado da imagem oficial.
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

# Dependências antes do código: mudar o código não reinstala tudo.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev

RUN useradd --create-home app && mkdir /data && chown app /data
USER app

ENV DATABASE_PATH=/data/tickets.db PATH="/app/.venv/bin:$PATH"
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "support_triage_agent.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
