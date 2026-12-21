"""OpenAI-compatible client tests. No live network."""

from __future__ import annotations

import pytest

from shared.llm.client import OpenAICompatClient
from shared.llm.parse import parse_json_object


class _FakeResponse:
    def __init__(self, payload: object) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> object:
        return self._payload


class _FakeClient:
    last: dict[str, object] = {}

    def __init__(self, *args: object, **kwargs: object) -> None:
        _FakeClient.last = {"init": kwargs}

    def __enter__(self) -> _FakeClient:
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def post(self, url: str, json: dict | None = None, headers: dict | None = None) -> _FakeResponse:
        _FakeClient.last.update({"url": url, "json": json, "headers": headers})
        return _FakeResponse(
            {"choices": [{"message": {"content": '{"extracted_fields": {"pue": 1.2}}'}}]}
        )


class _FakeHttpx:
    Client = _FakeClient


def test_complete_parses_chat_content(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shared.llm.client._import_httpx", lambda: _FakeHttpx)
    client = OpenAICompatClient(
        model="qwen-test",
        base_url="http://127.0.0.1:11434/v1",
        max_tokens=128,
        response_format_json=True,
    )
    text = client.complete("extract pue")
    assert parse_json_object(text)["extracted_fields"]["pue"] == 1.2
    assert _FakeClient.last["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    body = _FakeClient.last["json"]
    assert isinstance(body, dict)
    assert body["model"] == "qwen-test"
    assert body["temperature"] == 0
    assert body["response_format"] == {"type": "json_object"}


def test_default_sampling_is_deterministic_without_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("shared.llm.client._import_httpx", lambda: _FakeHttpx)
    client = OpenAICompatClient(model="qwen-test", base_url="http://127.0.0.1:11434/v1")
    client.complete("hello")
    body = _FakeClient.last["json"]
    assert isinstance(body, dict)
    assert body["temperature"] == 0
    assert "seed" not in body


def test_temperature_and_seed_vary_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shared.llm.client._import_httpx", lambda: _FakeHttpx)
    client = OpenAICompatClient(
        model="qwen-test",
        base_url="http://127.0.0.1:11434/v1",
        temperature=0.7,
        seed=100,
    )
    seeds = []
    for _ in range(3):
        client.complete("hello")
        body = _FakeClient.last["json"]
        assert isinstance(body, dict)
        assert body["temperature"] == 0.7
        seeds.append(body["seed"])
    # Same base seed, different call index: retries are not identical samples.
    assert seeds == [100, 101, 102]


def test_from_config_carries_sampling(tmp_path) -> None:
    from shared.llm.config import load_role_config

    path = tmp_path / "models.yaml"
    path.write_text(
        "pcoder:\n  provider: openai_compat\n  model: m\n  temperature: 0.6\n  seed: 7\n"
        "judge:\n  provider: openai_compat\n  model: m\n",
        encoding="utf-8",
    )
    pcoder = OpenAICompatClient.from_config(load_role_config("pcoder", path))
    judge = OpenAICompatClient.from_config(load_role_config("judge", path))
    assert (pcoder.temperature, pcoder.seed) == (0.6, 7)
    assert (judge.temperature, judge.seed) == (0.0, None)


def test_repo_models_yaml_varies_only_code_writing_roles() -> None:
    from shared.llm.config import load_role_config

    for role in ("programmer", "designer", "pcoder"):
        assert load_role_config(role).temperature > 0, role
    for role in ("requirements", "judge", "analyzer", "summarizer"):
        assert load_role_config(role).temperature == 0, role


def test_complete_sends_bearer_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shared.llm.client._import_httpx", lambda: _FakeHttpx)
    monkeypatch.setenv("QWEN_API_KEY", "secret-test-key")
    client = OpenAICompatClient(model="qwen-test", base_url="http://example.local/v1")
    client.complete("hello")
    headers = _FakeClient.last["headers"]
    assert isinstance(headers, dict)
    assert headers["Authorization"] == "Bearer secret-test-key"


def test_complete_rejects_empty_content(monkeypatch: pytest.MonkeyPatch) -> None:
    class EmptyHttpx:
        class Client(_FakeClient):
            def post(self, url: str, json: dict | None = None, headers: dict | None = None):
                return _FakeResponse({"choices": [{"message": {"content": "   "}}]})

    monkeypatch.setattr("shared.llm.client._import_httpx", lambda: EmptyHttpx)
    client = OpenAICompatClient(model="qwen-test", base_url="http://127.0.0.1:11434/v1")
    with pytest.raises(ValueError, match="empty"):
        client.complete("hello")


def test_complete_rejects_missing_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    class BadHttpx:
        class Client(_FakeClient):
            def post(self, url: str, json: dict | None = None, headers: dict | None = None):
                return _FakeResponse({"choices": []})

    monkeypatch.setattr("shared.llm.client._import_httpx", lambda: BadHttpx)
    client = OpenAICompatClient(model="qwen-test", base_url="http://127.0.0.1:11434/v1")
    with pytest.raises(ValueError, match="choices"):
        client.complete("hello")
