"""Tests for the batch-3 deepxiv/connectors fixes."""

from __future__ import annotations

import asyncio
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from scholartrace.config import Settings
from scholartrace.connectors import arxiv as arxiv_module
from scholartrace.connectors import base as base_module
from scholartrace.connectors.base import BaseConnector, _retry_after_seconds
from scholartrace.deepxiv import token_pool as token_pool_module
from scholartrace.deepxiv.reader import DeepXivReader, DeepXivRateLimitError
from scholartrace.deepxiv.token_pool import TokenPool
from scholartrace.models.schemas import AcquisitionState, RawCandidate
from scholartrace.services.fulltext import acquire_fulltext, read_cached_fulltext
from scholartrace.services.storage import StorageService


# ------------------------------------------------------------------
# 1. ACQUIRING rollback on cancellation
# ------------------------------------------------------------------
class _CancellingClient:
    async def get(self, url: str, **kwargs):
        raise asyncio.CancelledError()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass


@pytest.fixture
def _storage():
    with tempfile.TemporaryDirectory() as tmpdir:
        svc = StorageService(Path(tmpdir) / "test.db")
        svc.init_db()
        yield svc
        svc.close()


@pytest.fixture
def _settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", db_path=tmp_path / "data" / "test.db")


@pytest.mark.asyncio
async def test_cancelled_acquisition_rolls_back_to_missing_and_retryable(
    _storage, _settings
):
    from scholartrace.models.schemas import Work

    work = Work(title="Cancelled Paper", arxiv_id="2301.99999")
    saved = _storage.save_work(work)

    with patch(
        "scholartrace.services.fulltext.httpx.AsyncClient",
        return_value=_CancellingClient(),
    ):
        with pytest.raises(asyncio.CancelledError):
            await acquire_fulltext(saved, _storage, _settings)

    state = _storage.get_fulltext_state(saved.id)
    assert state is not None
    assert state.acquisition_state == AcquisitionState.MISSING

    payload = read_cached_fulltext(saved, _storage, _settings)
    assert payload["needs_acquisition"] is True


# ------------------------------------------------------------------
# 2. token_pool fill cooldown
# ------------------------------------------------------------------
@pytest.mark.asyncio
async def test_token_pool_fill_cooldown_prevents_repeat_registration(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[str] = []

    async def _fake_register(secret: str | None = None) -> str | None:
        calls.append(secret or "")
        return "fresh-token"

    monkeypatch.setattr(
        "scholartrace.deepxiv.reader.DeepXivReader.register",
        staticmethod(_fake_register),
    )

    pool = TokenPool(
        initial_tokens=["t1"],
        auto_register=True,
        pool_size=2,
        register_sdk_secret="sdk-secret",
    )

    # First get_token: t1 is active but active_count(1) < pool_size(2) -> one fill.
    assert await pool.get_token() == "t1"
    assert len(calls) == 1

    # Disable everything; without a cooldown every get_token would re-register.
    await pool.mark_auth_failed("t1")
    await pool.mark_auth_failed("fresh-token")
    with pytest.raises(RuntimeError):
        await pool.get_token()

    # Still within the cooldown: no additional registration attempt.
    assert len(calls) == 1

    # After the cooldown window, a fill is attempted again (and fails -> None).
    async def _failing_register(secret: str | None = None) -> str | None:
        calls.append("fail")
        return None

    monkeypatch.setattr(
        "scholartrace.deepxiv.reader.DeepXivReader.register",
        staticmethod(_failing_register),
    )
    pool._last_fill_at = None
    with pytest.raises(RuntimeError):
        await pool.get_token()
    assert calls[-1] == "fail"
    # Failed fill also enters the cooldown.
    assert pool._last_fill_at is not None


def test_token_label_is_hash_not_prefix():
    label = token_pool_module._token_label("super-secret-token")
    assert label != "super-se"
    assert len(label) == 8
    assert label == token_pool_module._token_label("super-secret-token")


# ------------------------------------------------------------------
# 3. Retry-After handling and total budget
# ------------------------------------------------------------------
def _response(status: int, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        status, headers=headers, request=httpx.Request("GET", "http://test")
    )


def test_retry_after_seconds_parses_delta_and_http_date():
    assert _retry_after_seconds(_response(429, {"retry-after": "7"})) == 7.0
    from datetime import datetime, timezone

    future = datetime.now(tz=timezone.utc) + timedelta(seconds=30)
    http_date = future.strftime("%a, %d %b %Y %H:%M:%S GMT")
    value = _retry_after_seconds(_response(429, {"retry-after": http_date}))
    assert value is not None and 25 <= value <= 35
    assert _retry_after_seconds(_response(429, {"retry-after": "garbage"})) is None
    assert _retry_after_seconds(_response(429)) is None


class _StubConnector(BaseConnector):
    source_name = "stub"

    async def search(self, query: str, max_results: int = 200) -> list[RawCandidate]:
        return []

    async def close(self) -> None:  # pragma: no cover - unused
        pass


class _ScriptedClient:
    def __init__(self, responses: list[httpx.Response]):
        self._responses = list(responses)

    async def get(self, path: str, **kwargs):
        return self._responses.pop(0)

    async def request(self, method: str, url: str, **kwargs):
        return self._responses.pop(0)


@pytest.mark.asyncio
async def test_retry_honors_retry_after_header(monkeypatch: pytest.MonkeyPatch):
    sleeps: list[float] = []

    async def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(base_module.asyncio, "sleep", _fake_sleep)

    connector = _StubConnector()
    client = _ScriptedClient(
        [
            _response(429, {"retry-after": "9"}),
            _response(200),
        ]
    )
    resp = await connector._http_get_with_retry(client, "/x", base_backoff=1.0)
    assert resp.status_code == 200
    # max(exponential 1s, retry-after 9s) == 9s
    assert sleeps == [9.0]


@pytest.mark.asyncio
async def test_retry_budget_cap_raises_last_error(monkeypatch: pytest.MonkeyPatch):
    class _FakeTime:
        def __init__(self):
            self.now = 0.0

        def monotonic(self) -> float:
            return self.now

    fake_time = _FakeTime()

    async def _fake_sleep(seconds: float) -> None:
        fake_time.now += seconds

    monkeypatch.setattr(base_module, "time", fake_time)
    monkeypatch.setattr(base_module.asyncio, "sleep", _fake_sleep)

    connector = _StubConnector()
    client = _ScriptedClient(
        [
            _response(429),
            _response(429, {"retry-after": "120"}),
            _response(200),
        ]
    )
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await connector._http_get_with_retry(client, "/x")
    assert exc_info.value.response.status_code == 429


# ------------------------------------------------------------------
# 4. arXiv minimum request interval
# ------------------------------------------------------------------
@pytest.mark.asyncio
async def test_arxiv_connector_enforces_min_interval(monkeypatch: pytest.MonkeyPatch):
    sleeps: list[float] = []

    async def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(arxiv_module.asyncio, "sleep", _fake_sleep)

    connector = arxiv_module.ArxivConnector()
    connector._client = _ScriptedClient(
        [
            _response(200),
            _response(200),
            _response(200),
        ]
    )

    import time as _time

    # First request: no wait (no previous request).
    await connector._throttled_get({"q": "1"})
    assert sleeps == []

    # Second request 0.5s after the previous one: wait ~2.5s more.
    arxiv_module._source_gate()["last_started"] = _time.monotonic() - 0.5
    await connector._throttled_get({"q": "2"})
    assert len(sleeps) == 1
    assert 2.0 <= sleeps[0] <= 2.5

    # Third request long after the previous one: no wait needed.
    arxiv_module._source_gate()["last_started"] = _time.monotonic() - 10.0
    await connector._throttled_get({"q": "3"})
    assert len(sleeps) == 1


# ------------------------------------------------------------------
# 5. reader 429 context preserved
# ------------------------------------------------------------------
@pytest.mark.asyncio
async def test_reader_429_exhaustion_raises_rate_limit_error(
    monkeypatch: pytest.MonkeyPatch,
):
    pool = TokenPool(initial_tokens=["tok-a", "tok-b", "tok-c"])

    reader = DeepXivReader.__new__(DeepXivReader)
    reader._pool = pool
    reader._client = _ScriptedClient(
        [
            _response(429, {"retry-after": "0"}),
            _response(429, {"retry-after": "0"}),
            _response(429, {"retry-after": "0"}),
        ]
    )

    async def _no_sleep(seconds: float) -> None:
        pass

    monkeypatch.setattr(
        "scholartrace.deepxiv.reader.asyncio.sleep",
        _no_sleep,
    )

    with pytest.raises(DeepXivRateLimitError) as exc_info:
        await reader._request_with_retry("GET", "/api/x")
    assert exc_info.value.status_code == 429
