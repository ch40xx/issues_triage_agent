import re

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_BLANK_RUNS = re.compile(r"\n{3,}")
TRUNCATION_MARKER = "\n[... truncated ...]"


def clean_body(body: str | None, max_chars: int = 6000) -> str:
    """Strip template comments (token cost, no signal); cap length for the context budget."""
    text = _HTML_COMMENT.sub("", body or "").replace("\r\n", "\n")
    text = _BLANK_RUNS.sub("\n\n", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + TRUNCATION_MARKER
    return text


_QUOTE_CHARS = "`'\" "


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(_QUOTE_CHARS).lower()


def quoted_in(detail: str, text: str) -> bool:
    """Is the model's quote really in this text? Case and whitespace don't count."""
    detail = _norm(detail)
    return bool(detail) and detail in _norm(text)
