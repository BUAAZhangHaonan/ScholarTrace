import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from scholartrace.config import Settings
from scholartrace.models.schemas import Theme, Work
from scholartrace.services.storage import StorageService
import scholartrace.services.retrieval as retrieval


@pytest.mark.asyncio
async def test_pipeline_cancellation_releases_model_slot_and_closes_client(tmp_path,monkeypatch):
    storage=StorageService(tmp_path/"state.db");storage.init_db()
    entered=asyncio.Event();closed=[];released=[]
    entry=SimpleNamespace(backend="deepseek",model="deepseek-flash",api_key="test",base_url="https://example.org",max_concurrent=1,in_cooldown=False)
    class Pool:
        entries=[entry]
        async def acquire(self,**kwargs):return entry
        def release(self,value,success):released.append((value,success))
    class Agent:
        def __init__(self,**kwargs):pass
        @staticmethod
        def build_stage2_prompt(**kwargs):return "Select"
        async def close(self):closed.append(True)
    async def select(*args,**kwargs):
        entered.set();await asyncio.Event().wait()
    monkeypatch.setattr(retrieval,"parse_theme",lambda text:Theme(document_text=text,parsed_queries=["q"]))
    monkeypatch.setattr(retrieval,"_collect_ranked_works",AsyncMock(return_value=([Work(title="A")],1,1)))
    monkeypatch.setattr(retrieval.ModelPool,"get",AsyncMock(return_value=Pool()))
    monkeypatch.setattr(retrieval,"DeepXivAgent",Agent)
    monkeypatch.setattr(retrieval,"_batched_select_papers",select)
    task=asyncio.create_task(retrieval.run_query_pipeline("Original",storage,Settings(_env_file=None)))
    await entered.wait();task.cancel()
    with pytest.raises(asyncio.CancelledError):await task
    assert released==[(entry,None)] and closed==[True]
