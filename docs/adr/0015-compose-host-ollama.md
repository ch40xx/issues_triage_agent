# 0015 — Compose: the API in a container, the model on the host over host networking

**Status:** accepted (M7)

## Context
M7 ships the project as `docker compose up`. It has to work from a fresh clone, with Docker or with uv. The
model server is Ollama, which on the dev machine runs as a systemd service on port 11434. The
NVIDIA container toolkit isn't installed, so a containerised Ollama would run on the CPU. Since M0,
`make docker-run` has used `--network host` because ufw drops bridge → host traffic
(`docs/learnings/m0-scaffold.md`). That was left as an open question for Compose.

## Decision
- **One `api` service; the model stays on the host.** Rejected: an `ollama` service in Compose. Without the
  toolkit it can't use the GPU here, it pulls the ~7 GB of models a second time, and the GPU guard and
  temperature notes of M5 are about the host's Ollama.
- **`network_mode: host`.** The container's `localhost` is the host's, so the default
  `LLM_BASE_URL=http://localhost:11434/v1` works unchanged. Rejected: the bridge network with a ufw rule
  for `docker0` → 11434. That changes the host firewall, and on a default install Ollama listens on
  127.0.0.1 only, so it would also need `OLLAMA_HOST=0.0.0.0`, which exposes it to the LAN.
- **Docker Desktop (Mac/Windows):** `compose.bridge.yaml` switches to the bridge network, publishes 8000
  and points `LLM_BASE_URL` at `host.docker.internal`. Only `/health` was checked (on Linux); model calls
  over the bridge are untested.
- **Data is a bind mount (`./data`), and the container runs as the host user** (`HOST_UID`/`HOST_GID`, set
  by `make up`, default 1000). The image's own user (999) can't write a host-owned directory. `data/.gitkeep`
  is committed: otherwise Docker creates a missing `./data` as root on a fresh clone. The variables aren't
  named `UID`/`GID` because bash makes `UID` read-only.
- `.env` is optional (`required: false`): a fresh clone runs on defaults. `TRIAGE_DB`/`CHECKPOINT_DB` are set
  in `compose.yaml` so a local `.env` can't point the container outside its mount.

## Consequences
- Host networking is Linux behaviour; the README says so and points Mac/Windows at the override.
- The container can reach every port on the host. Acceptable for a single-user dev tool, not for a shared
  deployment.
- The API loads the duplicate index on its first request, so after `make index` the container needs a
  restart (`make down && make up`).
