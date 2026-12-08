import logging

from fastapi import FastAPI

# message-only format: the llm client already emits one json object per line
logging.basicConfig(level=logging.INFO, format="%(message)s")
# httpx logs every request at info as plain text, which breaks the one-json-per-line log
logging.getLogger("httpx").setLevel(logging.WARNING)

app = FastAPI(title="triage-agent")


@app.get("/health")
def health() -> dict[str, str]:
    # liveness only; ollama being down shouldn't make the api look dead
    return {"status": "ok"}
