# M7 — Ship: Compose, README, diagram, demo

## What was new
- **Docker Compose.** One file declares how to build and run the container: build context, network,
  user, env files, volumes, healthcheck and restart policy, so `docker run` flags no longer live in the
  Makefile. An override file (`-f compose.yaml -f compose.bridge.yaml`) merges onto the base: scalars like
  `network_mode` are replaced, and maps like `environment` are merged key by key.
- **`network_mode: host`.** The container shares the host's network stack: its `localhost` is the host's,
  and `ports:` has no effect. That's why the default `LLM_BASE_URL` works unchanged. The cost is that the
  container can reach every port on the host.
- **Bind-mount ownership.** The container writes files with its own uid. The image's user is 999, the
  host's is 1000, so `user: "${HOST_UID}:${HOST_GID}"` makes the container write as the host user.
- **Healthcheck without curl.** The slim image has no curl, so the check is a `python -c urllib…`
  one-liner. `docker inspect -f '{{.State.Health.Status}}'` is what the scripts wait on.
- **Drawing the graph from code.** `compiled.get_graph().draw_mermaid()` gives Mermaid text for the compiled
  graph. Conditional edges are dashed. Their targets come from the path map passed to
  `add_conditional_edges`, so a router without one would be drawn with an edge to every node. `make diagram`
  writes it between markers in the README, and a test fails when that copy is stale.

## What broke or surprised
- **`UID` is read-only in bash.** `UID=$(id -u) docker compose up` fails in a Makefile whose `/bin/sh` is
  bash, so the variables are `HOST_UID`/`HOST_GID`.
- **A missing bind-mount source is created as root.** On a fresh clone without `./data`, Docker would
  create it owned by root and the container couldn't write. `data/.gitkeep` makes the clone carry the
  directory.
- **GitHub doesn't embed `.mmd` files in a README.** The first version wrote `docs/graph.mmd` and the README
  would have needed a hand-pasted copy, which can drift. The block now lives in the README itself.
- **My own copy step broke the first live check:** `rsync --exclude 'data/*'` matches at every depth and
  dropped `src/triage_agent/data/`. The image was fine; the copy wasn't. Anchor rsync patterns (`/data/*`).
- **A wrong assumption about Ollama:** I wrote that Ollama listens on 127.0.0.1 only. `ss` shows `*:11434`
  on this machine. ufw is the real reason the bridge route fails. Fixed in the ADR and the compose comments
  before commit.
- **The demo's MCP shot disagreed with the agent.** For #13319 the agent proposed #1187, while
  `find_similar(13319)` put it 6th. This is the M6 open question (stored document vector vs the agent's
  query-prefixed search), now seen in a live example.

## Checked
- `docker compose config -q` for both files.
- Live, on a copy of `data/`: `make up` → healthy → `POST /triage {"number": 13319}` (label `bug`, missing
  pytest version, duplicate #1187 with the shared detail, 11.9 s with the model loading cold) → approve with
  an edited comment → 409 on re-send → 2 `actions` rows, files owned by uid 1000.
- Fresh `git clone` of the branch, no `.env`, empty `data/`: Compose and `uv run` both triage pasted text
  and apply the decision, with `duplicate_search_off` logged. `{"number": …}` returns 404.
- `compose.bridge.yaml`: `/health` through the published port only.
