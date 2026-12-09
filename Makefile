.PHONY: install lint fmt test smoke run mcp diagram up down logs docker-build docker-run fetch fetch-corpus split label label-audit eval eval-dev index eval-retrieval answers-status answers-export report draft-audit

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

# m6: the read-only mcp server on stdio (claude code starts it itself from .mcp.json)
mcp:
	uv run python -m triage_agent.mcp_server

# m7: the api in compose, model on the host's ollama (ADR 0015). uid/gid so the container can
# write ./data (not UID: bash makes that one read-only)
up:
	HOST_UID=$(shell id -u) HOST_GID=$(shell id -g) docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f api

# m7: redraw the served graph in README.md from the code; a test fails when it is stale
diagram:
	uv run python -m triage_agent.graph.diagram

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
# m5: sampler seed, one per pass (`make eval SYSTEM=agent SEED=2`); recorded in the results meta
SEED_ARG := $(if $(SEED),--seed $(SEED),)

# `make eval-dev SYSTEM=baseline` for the single-prompt baseline
eval-dev:
	LLM_BACKEND=$(BACKEND) uv run $(ENV_FILE) python -m triage_agent.evals.run_eval --system $(SYSTEM) --split dev $(SEED_ARG)

# refuses to run until holdout labels and the human audit exist
eval:
	LLM_BACKEND=$(BACKEND) uv run $(ENV_FILE) python -m triage_agent.evals.run_eval --system $(SYSTEM) --split holdout $(SEED_ARG)

# m3: embedding + keyword indexes over the corpus, then retrieval-only metrics on dev pairs
index:
	uv run python -m triage_agent.dups.index $(if $(RECIPES),$(foreach r,$(RECIPES),--recipe $(r)),)

SPLIT ?= dev
eval-retrieval:
	uv run python -m triage_agent.evals.retrieval --split $(SPLIT)

# m5: agent vs baseline over seeded passes, one file per pass, paired in order
# make report BASELINE="b1.json b2.json b3.json" AGENT="a1.json a2.json a3.json" RETRIEVAL=r.json
report:
	uv run python -m triage_agent.evals.report --baseline $(BASELINE) --agent $(AGENT) $(if $(RETRIEVAL),--retrieval $(RETRIEVAL),)

# m5: 10 fixed drafts from one agent results file, scored blind by a human
draft-audit:
	uv run python -m triage_agent.evals.draft_score --results $(RESULTS) --audit

answers-status:
	uv run python -m triage_agent.llm.answers status

answers-export:
	uv run python -m triage_agent.llm.answers export
