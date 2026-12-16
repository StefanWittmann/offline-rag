# offline-rag im Container: Chat-Seite und Einlesen.
# Der Modellserver (oMLX oder Splash) läuft weiter auf dem Mac selbst, denn Docker auf dem Mac
# hat keinen Zugriff auf die Apple-GPU. Der Container erreicht ihn über host.docker.internal.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY offline_rag ./offline_rag
RUN uv sync --frozen --no-dev

ENV MODELL_URL=http://host.docker.internal:8000/v1 \
    OFFLINE_RAG_DATEN=/daten \
    PYTHONUNBUFFERED=1 \
    TZ=Europe/Berlin
VOLUME ["/daten"]
EXPOSE 8765
RUN useradd --create-home rag && mkdir -p /daten && chown rag /daten
USER rag
CMD ["offline-rag", "web", "--host", "0.0.0.0", "--port", "8765"]
