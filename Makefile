.PHONY: install lint fmt test smoke run docker-build docker-run

IMAGE := triage-agent

install:
	uv sync --locked

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest -q

# needs ollama running locally with the default model pulled
smoke:
	uv run pytest -q -m ollama

run:
	uv run uvicorn triage_agent.api.main:app --reload --port 8000

docker-build:
	docker build -t $(IMAGE) .

# host networking so the container's localhost is the host's ollama; the bridge +
# host.docker.internal route gets dropped by ufw here (see docs/learnings/m0-scaffold.md)
docker-run:
	docker run --rm --network host $(IMAGE)
