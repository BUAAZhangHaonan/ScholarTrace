import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from scholartrace.services.runtime_limits import RuntimeBudgetManager, BudgetPolicy, RateLimitExceeded
from scholartrace.services.retrieval import _fan_out_query, ModelPool, ModelPoolEntry
from scholartrace.services.dedup import deduplicate_candidates
from scholartrace.models.schemas import RawCandidate


@pytest.mark.asyncio
async def test_source_failures_are_observable_while_successful_hits_survive():
    success=SimpleNamespace(source_name="good",search=AsyncMock(return_value=[RawCandidate(title="retained")]))
    failed=SimpleNamespace(source_name="bad",search=AsyncMock(side_effect=TimeoutError()))
    diagnostics=[]
    result=await _fan_out_query([success,failed],"full query",5,diagnostics=diagnostics)
    assert [c.title for c in result]==["retained"]
    assert [d["status"] for d in diagnostics]==["success","error"]
    assert diagnostics[1]["query"]=="full query" and diagnostics[1]["error_code"]=="request_timeout"
    assert diagnostics[1]["retryable"] is True


@pytest.mark.asyncio
async def test_queue_waits_then_releases_and_has_bounded_timeout():
    manager=RuntimeBudgetManager(); policy=BudgetPolicy("test",100,60,concurrency=1,queue_timeout_seconds=.02)
    await manager._acquire(policy,"a")
    with pytest.raises(RateLimitExceeded): await manager._acquire(policy,"b")
    waiting=asyncio.create_task(manager._acquire(policy,"b"))
    await asyncio.sleep(0)
    await manager._release(policy)
    await waiting
    await manager._release(policy)
    assert manager._inflight["test"]==0
