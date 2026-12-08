.PHONY: install lint fmt test smoke run docker-build docker-run fetch fetch-corpus split label label-audit eval eval-dev index eval-retrieval answers-status answers-export

IMAGE := triage-agent
# load .env only if it exists; uv errors on a missing --env-file
ENV_FILE := $(if $(wildcard .env),--env-file .env,)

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

# m1 data pipeline: fetch -> split -> label (by hand) -> eval
fetch:
	uv run $(ENV_FILE) python -m triage_agent.data.fetch

# m3: every issue (for duplicate search) + duplicate marks from all timelines
fetch-corpus:
	uv run $(ENV_FILE) python -m triage_agent.data.fetch --corpus

split:
	uv run python -m triage_agent.data.split

label:
	uv run python -m triage_agent.data.label_missing

# 20 fixed holdout bugs, labelled blind by a human to check the model labeller
label-audit:
	uv run python -m triage_agent.data.label_missing --audit

SYSTEM ?= agent
# where model answers come from: local (ollama/gpu) or subagent (claude code subagents, no gpu;
# a run stops with exit 3 while answers are pending: `make answers-export`, answer, import, resume)
BACKEND ?= local

# `make eval-dev SYSTEM=baseline` for the single-prompt baseline
eval-dev:
	LLM_BACKEND=$(BACKEND) uv run $(ENV_FILE) python -m triage_agent.evals.run_eval --system $(SYSTEM) --split dev

# refuses to run until holdout labels and the human audit exist
eval:
	LLM_BACKEND=$(BACKEND) uv run $(ENV_FILE) python -m triage_agent.evals.run_eval --system $(SYSTEM) --split holdout

# m3: embedding + keyword indexes over the corpus, then retrieval-only metrics on dev pairs
index:
	uv run python -m triage_agent.dups.index $(if $(RECIPES),$(foreach r,$(RECIPES),--recipe $(r)),)

eval-retrieval:
	uv run python -m triage_agent.evals.retrieval --split dev

answers-status:
	uv run python -m triage_agent.llm.answers status

answers-export:
	uv run python -m triage_agent.llm.answers export
