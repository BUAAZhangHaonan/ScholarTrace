"""Offline regression never contacts an unmocked provider or remote service."""
import httpx
import pytest


@pytest.fixture(autouse=True)
def no_unmocked_network(monkeypatch):
    def blocked(self, request):
        raise AssertionError("External HTTP requires an explicit integration harness with mocked unit-test transport")
    async def async_blocked(self, request):
        return blocked(self, request)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", blocked)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", async_blocked)
