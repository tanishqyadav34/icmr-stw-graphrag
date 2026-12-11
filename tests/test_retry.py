"""429 retry / quota logic tests with a mocked client (no network)."""

from __future__ import annotations

import pytest

import llm


class FakeResponse:
    def __init__(self, headers):
        self.headers = headers


class Fake429(Exception):
    status_code = 429

    def __init__(self, message="rate limit", headers=None):
        super().__init__(message)
        self.response = FakeResponse(headers or {})


class FakeMessage:
    content = '{"ok": true}'


class FakeChoice:
    message = FakeMessage()


class FakeUsage:
    prompt_tokens = 10
    completion_tokens = 5


class FakeCompletion:
    choices = [FakeChoice()]
    usage = FakeUsage()


class FakeCompletions:
    def __init__(self, behaviours):
        self.behaviours = behaviours
        self.calls = 0

    def create(self, **kwargs):
        behaviour = self.behaviours[min(self.calls, len(self.behaviours) - 1)]
        self.calls += 1
        if isinstance(behaviour, Exception):
            raise behaviour
        return FakeCompletion()


class FakeChat:
    def __init__(self, behaviours):
        self.completions = FakeCompletions(behaviours)


class FakeClient:
    def __init__(self, behaviours):
        self.chat = FakeChat(behaviours)


@pytest.fixture(autouse=True)
def _no_cache_no_throttle(monkeypatch):
    monkeypatch.setattr(llm, "_read_cache", lambda key: None)
    monkeypatch.setattr(llm, "_write_cache", lambda key, data: None)

    class _DummyThrottle:
        def acquire(self, tokens):
            return None

    monkeypatch.setattr(llm, "_throttle_for", lambda model: _DummyThrottle())
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def test_429_retry_after_then_success(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", lambda s: sleeps.append(s))
    client = FakeClient([Fake429("rate limit", {"retry-after": "7"}), None])
    monkeypatch.setattr(llm, "_client_get", lambda: client)

    out = llm.chat([{"role": "user", "content": "hi"}], model="m", stage="test")
    assert out == '{"ok": true}'
    assert sleeps == [7.0]
    assert client.chat.completions.calls == 2


def test_429_backoff_without_header(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", lambda s: sleeps.append(s))
    client = FakeClient([Fake429(), Fake429(), None])
    monkeypatch.setattr(llm, "_client_get", lambda: client)

    llm.chat([{"role": "user", "content": "hi"}], model="m", stage="test")
    assert len(sleeps) == 2
    assert 1.0 <= sleeps[0] <= 1.6   # 1s + jitter
    assert 2.0 <= sleeps[1] <= 2.6   # 2s + jitter


def test_daily_quota_raises(monkeypatch):
    client = FakeClient([Fake429("tokens per day limit reached")])
    monkeypatch.setattr(llm, "_client_get", lambda: client)
    with pytest.raises(llm.DailyQuotaExhausted):
        llm.chat([{"role": "user", "content": "hi"}], model="m", stage="test")


def test_non_429_4xx_raises_immediately(monkeypatch):
    class Fake404(Exception):
        status_code = 404
        response = FakeResponse({})

    client = FakeClient([Fake404("nope")])
    monkeypatch.setattr(llm, "_client_get", lambda: client)
    with pytest.raises(Fake404):
        llm.chat([{"role": "user", "content": "hi"}], model="m", stage="test")
