"""Provenance for results files: which weights and which code produced the numbers."""

import subprocess
from typing import Any

import httpx

from triage_agent.config import get_settings


def model_digest(model: str) -> str | None:
    """Ollama-only: the digest pins the exact weights; a tag like qwen3.5:9b can be re-pulled."""
    base = get_settings().llm_base_url.removesuffix("/").removesuffix("/v1")
    try:
        tags = httpx.get(f"{base}/api/tags", timeout=5).json()
    except (httpx.HTTPError, ValueError):
        return None
    # an untagged name like nomic-embed-text is listed by ollama as nomic-embed-text:latest
    names = {model, f"{model}:latest"}
    return next((m["digest"] for m in tags.get("models", []) if m["name"] in names), None)


def git_state() -> dict[str, Any]:
    def run(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()

    # list the files, not just a flag: a dirty tree is only a problem if code changed
    changed = [
        line.split(maxsplit=1)[1] for line in run("git", "status", "--porcelain").splitlines()
    ]
    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "dirty": bool(changed),
        "dirty_files": changed,
    }
