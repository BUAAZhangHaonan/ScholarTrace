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
async def test_dblp_bot_challenge_is_classified_without_json_error():
    connector=DblpConnector(Settings(_env_file=None))
    def handler(request):
        assert request.url.path=="/search/publ/api"
        return httpx.Response(200,headers={"content-type":"text/html"},text="<title>Making sure you&#39;re not a bot!</title>")
    await connector._client.aclose()
    connector._client=httpx.AsyncClient(base_url="https://dblp.org",transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(SourceError) as error:await connector.search("attribution",1)
        assert error.value.code=="upstream_bot_challenge"
        assert error.value.http_status==200 and not error.value.retryable
    finally:await connector.close()
