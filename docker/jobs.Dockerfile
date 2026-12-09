FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md params.yaml ./
COPY src ./src
COPY config ./config
COPY schemas ./schemas
RUN python -m pip install --no-cache-dir ".[jobs]"

RUN useradd --create-home app \
    && mkdir -p /data/snapshots /reports /app/models /app/reports \
    && chown -R app:app /data /reports /app/models /app/reports

USER app
