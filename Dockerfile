# Public Docker hosting (Render Free Web Service, ADR-016) contest MCP server image (TC-06)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Git is required by git_runner for Path B public GitHub clones & structure inspection.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (UID 1000)
RUN useradd -m -u 1000 user

WORKDIR /app

COPY backend/requirements.lock /app/backend/requirements.lock
RUN grep -viE '^(pywin32|pypiwin32|wmi)==' /app/backend/requirements.lock > /tmp/requirements-linux.txt \
    && pip install --no-cache-dir -r /tmp/requirements-linux.txt \
    && rm -f /tmp/requirements-linux.txt

COPY backend/pyproject.toml /app/backend/pyproject.toml
COPY backend/alembic.ini /app/backend/alembic.ini
COPY backend/alembic /app/backend/alembic
COPY backend/app /app/backend/app
# Owner-reviewed demo seed (path A). Not committed to the DevTrace repo; placed here by
# scripts/export_contest_space.py (or manually for a local docker build).
COPY contest_seed/ /app/contest_seed/

RUN mkdir -p /app/runtime_data/logs /app/runtime_data/repos \
    && chown -R user:user /app/runtime_data

USER user

# Non-secret contest defaults; DEVTRACE_MCP_API_KEY must be injected via hosting secrets.
ENV PYTHONPATH=/app/backend \
    DEVTRACE_PROFILE=contest \
    DEVTRACE_CONTEST_HOST=0.0.0.0 \
    DEVTRACE_CONTEST_PORT=7860 \
    DEVTRACE_DB_URL=sqlite:////app/runtime_data/devtrace_contest.db \
    DEVTRACE_LOG_DIR=/app/runtime_data/logs \
    DEVTRACE_REPOS_DIR=/app/runtime_data/repos \
    DEVTRACE_DEMO_SEED_FILE=/app/contest_seed/demo_seed.json

EXPOSE 7860

CMD ["python", "-m", "app.contest_entrypoint"]
