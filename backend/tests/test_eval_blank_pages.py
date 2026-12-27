"""Tests for how evals/blank_pages.py judges a reply. Ollama is faked, the eval itself is run by hand."""

import pytest
import requests

from evals import blank_pages


class FakeResponse:
    status_code = 200

    def __init__(self, content: str = "") -> None:
        self.content = content

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict:
        return {"message": {"content": self.content}}


@pytest.fixture
def ollama(monkeypatch):
    """Returns a function that sets what the fake Ollama does for every page."""
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse())
    return lambda post: monkeypatch.setattr(requests, "post", post)


def test_an_empty_reply_passes_every_case(ollama):
    ollama(lambda *a, **k: FakeResponse(""))

    assert list(blank_pages.run("some-model").values()) == ["", "", ""]


def test_text_in_the_markdown_fails_and_is_shown(ollama):
    ollama(lambda *a, **k: FakeResponse("The page is blank."))

    assert all("The page is blank." in problem for problem in blank_pages.run("some-model").values())


def test_a_timeout_is_not_taken_for_an_empty_page(ollama):
    def time_out(*args, **kwargs):
        raise requests.exceptions.ReadTimeout("Read timed out")

    ollama(time_out)

    assert all("Read timed out" in problem for problem in blank_pages.run("some-model").values())
