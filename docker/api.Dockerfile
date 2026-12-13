FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY config ./config
RUN --mount=type=cache,target=/root/.cache/pip python - <<'PYTHON'
import subprocess, sys, tomllib
with open("pyproject.toml","rb") as f:
    project = tomllib.load(f)["project"]
packages = project["dependencies"] + project["optional-dependencies"]["api"]
subprocess.run([sys.executable,"-m","pip","install",*packages],check=True)
PYTHON
COPY src ./src
RUN python -m pip install --no-cache-dir --no-deps .

RUN useradd --create-home app \
    && mkdir -p /models \
    && chown app:app /models

USER app
EXPOSE 8000
CMD ["uvicorn", "wlm.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
