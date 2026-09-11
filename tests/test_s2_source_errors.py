import asyncio
import httpx
import pytest
from scholartrace.config import Settings
from scholartrace.connectors.base import SourceError
from scholartrace.connectors.dblp import DblpConnector
from scholartrace.connectors.semantic_scholar import SemanticScholarConnector
from scholartrace.connectors.arxiv import ArxivConnector
from scholartrace.services.retrieval import _fan_out_query


@pytest.mark.asyncio
async def test_s2_exhausted_429_is_failure_not_empty_success(monkeypatch):
    connector=SemanticScholarConnector(Settings(_env_file=None));calls=[]
    def handler(request):
        calls.append(1);return httpx.Response(429,json={"message":"Too Many Requests"})
    await connector._client.aclose()
    connector._client=httpx.AsyncClient(base_url="https://api.semanticscholar.org/graph/v1",transport=httpx.MockTransport(handler))
    async def no_sleep(seconds):pass
    monkeypatch.setattr("scholartrace.connectors.semantic_scholar.asyncio.sleep",no_sleep)
    diagnostics=[]
    try:
        assert await _fan_out_query([connector],"attribution",1,diagnostics=diagnostics)==[]
        assert len(calls)==3
        assert diagnostics[0]["status"]=="error" and diagnostics[0]["error_code"]=="rate_limited"
        assert diagnostics[0]["http_status"]==429 and diagnostics[0]["retryable"]
    finally:await connector.close()
