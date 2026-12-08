# pattern from astral-sh/uv-docker-example (multistage)
FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim AS builder
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1 UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# deps first, project second: code edits don't invalidate the dependency layer.
# plain COPY instead of buildkit cache/bind mounts so the legacy builder works too
COPY uv.lock pyproject.toml ./
RUN uv sync --locked --no-install-project
COPY . /app
RUN uv sync --locked --no-editable

# must match the builder's python, the venv hardcodes the interpreter path
FROM python:3.12-slim-trixie
RUN groupadd --system --gid 999 nonroot \
 && useradd --system --gid 999 --uid 999 --create-home nonroot
COPY --from=builder --chown=nonroot:nonroot /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER nonroot
WORKDIR /app
EXPOSE 8000
CMD ["uvicorn", "triage_agent.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
