FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md params.yaml ./
COPY config ./config
COPY schemas ./schemas
RUN --mount=type=cache,target=/root/.cache/pip python - <<'PYTHON'
import subprocess, sys, tomllib
with open("pyproject.toml","rb") as f:
    project = tomllib.load(f)["project"]
packages = project["dependencies"] + project["optional-dependencies"]["jobs"]
subprocess.run([sys.executable,"-m","pip","install",*packages],check=True)
PYTHON
COPY src ./src
RUN python -m pip install --no-cache-dir --no-deps .

RUN useradd --create-home app \
    && mkdir -p /data/snapshots /reports /app/models /app/reports \
    && chown -R app:app /data /reports /app/models /app/reports

USER app
