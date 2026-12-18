FROM python:3.12-slim AS builder

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements-api.txt

FROM python:3.12-slim

RUN apt-get update \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=builder /install /usr/local
COPY config.yaml .
COPY src/ ./src/
COPY --chown=app:app artefakty ./artefakty

USER app
RUN test -r artefakty/model/MLmodel && test -r artefakty/model/model-info.json
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
