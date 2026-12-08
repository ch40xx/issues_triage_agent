# M0 — Scaffold

## What was new
- **FastAPI and uvicorn:** decorated functions become routes; uvicorn is the server process.
  `TestClient` calls the app in-process.
- **OpenAI-compatible API:** Ollama speaks the same request and response format, so the `openai` SDK
  works with a different `base_url`. Token counts come from `resp.usage`.
- **The SDK already retries:** `max_retries` (default 2, with backoff) and `timeout` are client options, so
  there's no hand-written retry loop.
- **Reasoning tokens:** scratch work the model writes before answering, which uses the token budget.
  See ADR 0003.
- **Testing through dependency injection:** `chat(client=...)` accepts any object with
  `.chat.completions.create()`. Tests pass a fake that returns real `ChatCompletion` objects, so they break if
  the response shape we rely on changes.
- **pytest markers:** `-m 'not ollama'` in `addopts` keeps the live test out of `make test` and CI;
  `make smoke` runs only that test.
- **Two-stage Docker build with uv:** stage 1 has uv and builds `.venv`; stage 2 is plain Python and just copies
  `.venv` in. The Python versions must match, because the venv records the interpreter's path.
- **GitHub Actions:** `setup-uv` is pinned to a commit SHA; `uv sync --locked` fails if the lockfile is stale.

## What broke
- **Empty answers:** qwen3.5 thinks by default on `/v1` and spent the whole `max_tokens` on reasoning, so
  `content` was empty. The fix is `reasoning_effort="none"`; `think: false` only works on Ollama's native API.
- **`docker build` failed on `--mount`:** cache and bind mounts need BuildKit, and this machine has only the
  legacy builder (no buildx). Replaced them with `COPY uv.lock pyproject.toml` followed by
  `uv sync --no-install-project`, which keeps the dependency layer cached on any builder.
- **The container couldn't reach Ollama:** `host.docker.internal` resolved to the docker bridge, but ufw drops
  bridge → host traffic, so calls hung until the timeout. Ollama was already listening on `0.0.0.0`, so that
  wasn't the cause. `make docker-run` uses `--network host` instead. The alternative is a ufw rule allowing
  `docker0` → port 11434.
- **ruff reformatted a vendored skill script** under `.claude/`. Fixed by excluding `.claude` in `pyproject.toml`.
- **httpx logged each request as plain text,** breaking the one-JSON-object-per-line logs. The API now sets the
  httpx logger to WARNING.
