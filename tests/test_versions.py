import pytest

from triage_agent.versions import find_pytest_version


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("platform linux -- Python 3.12.1, pytest-8.3.2, pluggy-1.5.0", "8.3.2"),
        ("pip install pytest==8.3.2", "8.3.2"),
        ("pytest 9.0.0 on Windows", "9.0.0"),
        ("$ pytest --version\npytest 8.4.1", "8.4.1"),
        ("Package    Version\npytest     7.4.4\npluggy     1.3.0", "7.4.4"),
        ("pytest version 8.3", "8.3"),
        ("pytest: 9.1.1", "9.1.1"),
        ("PyTest v8.2.0", "8.2.0"),
        ("pytest-9.1.0.dev42+g1234", "9.1.0.dev42"),
        # phrasings found in real dev-set reports
        ("With `pytest` 8.4, this change causes", "8.4"),
        ("Pytest version is `7.4.2`", "7.4.2"),
        ("pytest is 8.0.0, OS is ubuntu-20.04", "8.0.0"),
    ],
)
def test_finds_version(text, expected):
    assert find_pytest_version(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "pytest>=9",  # a constraint, not the version in use
        "using the latest pytest",
        "pytest 8",  # major only: too vague per the rubric's spirit
        "Python 3.12.1",
        "pytest-xdist 3.5.0",  # a plugin, not pytest
        "On 8.0.0 it starts looking",  # bare number: could be anything
        "",
    ],
)
def test_no_version(text):
    assert find_pytest_version(text) is None
