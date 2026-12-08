"""Deterministic check for rubric v2 criterion 3: does a bug report state its pytest version?

A regex, not an LLM: the forms are a small fixed set, and code is exact, free and testable.
Known gap: reports about pytest's own dev checkout ("on main") have no number to find.
"""

import re

_VERSION = r"v?(\d+\.\d+(?:\.\d+)?(?:\.?(?:dev|rc|a|b)\d+)?)"
_PATTERNS = [
    # session header: "platform linux -- Python 3.12.1, pytest-8.3.2, pluggy-1.5.0"
    re.compile(rf"\bpytest-{_VERSION}", re.IGNORECASE),
    # pip-style pins: "pytest==8.3.2", "pytest>=8.0" doesn't name the version actually used
    re.compile(rf"\bpytest\s*==\s*{_VERSION}", re.IGNORECASE),
    # prose / `pytest --version` / pip list: "pytest 8.3.2", "pytest version is `7.4.2`",
    # "`pytest` 8.4", "pytest is 8.0.0", "pytest: 9.0"; markdown backticks are common
    re.compile(rf"\bpytest`?(?:\s+version)?(?:\s+is)?\s*[:=]?\s+`?{_VERSION}\b", re.IGNORECASE),
    # "pytest v8.3.2" / "pytest8.3.2" are rare but unambiguous
    re.compile(r"\bpytest\s*v(\d+\.\d+(?:\.\d+)?)\b", re.IGNORECASE),
]


def find_pytest_version(text: str) -> str | None:
    for pattern in _PATTERNS:
        match = pattern.search(text or "")
        if match:
            return match.group(1)
    return None
