import asyncio,json
from types import SimpleNamespace
import pytest
from scholartrace.services.query_requests import execute_query, QueryRequests
from scholartrace.services.costs import current_tracker


@pytest.mark.asyncio
async def test_same_id_concurrent_and_completed_reuse_one_generation(tmp_path):
    storage=SimpleNamespace(db_path=tmp_path/"state.db");calls=[]
    async def action():
        calls.append(1);attempt=current_tracker().start("selection","deepseek-flash")
        await asyncio.sleep(.01)
        current_tracker().finish(attempt,error=TimeoutError())
        return json.dumps({"status":"partial","papers":[{"title":"retained"}]})
    owner,waiter=await asyncio.gather(execute_query(storage,"one",{"input":"a"},action),
        execute_query(storage,"one",{"input":"a"},action))
    owner,waiter=map(json.loads,(owner,waiter))
    assert len(calls)==1 and owner["cost"]["model_calls"]==1
    assert waiter["cost"]["reused_result"] and waiter["cost"]["model_calls"]==0
    assert waiter["original_cost"]["unknown_calls"]==1
    repeat=json.loads(await execute_query(storage,"one",{"input":"a"},action))
    assert repeat["papers"]==owner["papers"] and len(calls)==1
    with pytest.raises(ValueError): await execute_query(storage,"one",{"input":"changed"},action)


@pytest.mark.asyncio
async def test_cancelled_waiter_does_not_cancel_generation_and_restart_does_not_repeat(tmp_path):
    storage=SimpleNamespace(db_path=tmp_path/"state.db");started=asyncio.Event();release=asyncio.Event();calls=[]
    async def action():
        calls.append(1);started.set();await release.wait();return '{"papers":[]}'
    client=asyncio.create_task(execute_query(storage,"one",{},action));await started.wait()
    client.cancel()
    with pytest.raises(asyncio.CancelledError):await client
    release.set();await asyncio.sleep(.01)
    assert json.loads(await execute_query(storage,"one",{},action))["cost"]["reused_result"]
    repository=QueryRequests(storage);repository.claim("interrupted",{})
    repository.partial("interrupted", {"stage":"retrieved_candidates", "selection_completed":False, "candidates":[{"title":"retained"}]})
    result=json.loads(await execute_query(storage,"interrupted",{},action))
    assert result["status"]=="interrupted" and len(calls)==1
    assert result["recovered_material"]["candidates"][0]["title"]=="retained"
    assert result["recovered_material"]["selection_completed"] is False
    assert result["cost"]["model_calls"]==0
