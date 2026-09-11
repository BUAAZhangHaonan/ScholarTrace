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
async def test_arxiv_queue_wait_does_not_consume_admitted_request_timeout(monkeypatch):
    import scholartrace.connectors.arxiv as module
    monkeypatch.setattr(module,"_MIN_REQUEST_INTERVAL_SECONDS",0)
    first=ArxivConnector(Settings(_env_file=None));second=ArxivConnector(Settings(_env_file=None))
    entered=asyncio.Event();first_active=False
    async def slow(*args,**kwargs):
        nonlocal first_active
        first_active=True;entered.set()
        try:await asyncio.sleep(1)
        finally:first_active=False
    async def fast(*args,**kwargs):
        assert not first_active
        return httpx.Response(200,text='<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Relevant</title><id>https://arxiv.org/abs/2601.12345</id></entry></feed>')
    monkeypatch.setattr(first,"_http_get_with_retry",slow)
    monkeypatch.setattr(second,"_http_get_with_retry",fast)
    diagnostics=[]
    try:
        task=asyncio.create_task(_fan_out_query([first],"slow",1,connector_timeout=.03,diagnostics=diagnostics))
        await entered.wait()
        queued=asyncio.create_task(_fan_out_query([second],"fast",1,connector_timeout=.01,diagnostics=diagnostics))
        slow_result,fast_result=await asyncio.gather(task,queued)
        assert slow_result==[] and len(fast_result)==1
        assert any(d["error_code"]=="request_timeout" for d in diagnostics)
        assert any(d["status"]=="success" for d in diagnostics)
    finally:
        await first.close();await second.close()


@pytest.mark.asyncio
async def test_arxiv_retry_honors_source_interval(monkeypatch):
    from scholartrace.connectors import arxiv as module
    calls=[];sleeps=[]
    def handler(request):
        calls.append(1)
        return httpx.Response(503 if len(calls)==1 else 200,text='<feed xmlns="http://www.w3.org/2005/Atom"/>')
    connector=ArxivConnector(Settings(_env_file=None))
    await connector._client.aclose()
    connector._client=httpx.AsyncClient(base_url="https://export.arxiv.org/api",transport=httpx.MockTransport(handler))
    async def sleep(seconds):sleeps.append(seconds)
    monkeypatch.setattr(module.asyncio,"sleep",sleep)
    try:
        assert await connector.search("test",1)==[]
        assert len(calls)==2 and sleeps[0]>=3
    finally:await connector.close()
