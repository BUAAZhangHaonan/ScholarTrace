import asyncio,json
from datetime import datetime,timezone
from decimal import Decimal
import httpx
import pytest
from scholartrace.services.costs import CostTracker,begin_tracking,end_tracking,current_tracker,tracked_async_post,tracked_sync_post,price_attempt


def response(usage=None, status=200, model="deepseek-flash"):
    return httpx.Response(status,request=httpx.Request("POST","https://example.org"),json={
        "id":"provider-request", "model":model, "usage":usage, "choices":[{"message":{"content":"[]"}}]})


def test_usage_cost_retains_missing_cache_range_and_unknown_sent_calls():
    tracker=CostTracker(); attempt=tracker.start("selection","deepseek-flash")
    tracker.finish(attempt,response=response({"prompt_tokens":1000,"completion_tokens":100}))
    cost=tracker.summary()
    assert cost["complete"] and Decimal(cost["lower_cny"])<Decimal(cost["upper_cny"])
    assert cost["total_cny"] is None and cost["basis"]=="estimated_usage"
    failure=tracker.start("selection","deepseek-flash");tracker.finish(failure,error=TimeoutError())
    cost=tracker.summary()
    assert cost["model_calls"]==2 and cost["unknown_calls"]==1 and cost["upper_cny"] is None
    assert cost["total_cny"] is None and not cost["complete"]
    assert cost["attempts"][1]["lower_cny"] is None


def test_crossing_peak_boundary_is_a_range_not_an_invented_billing_instant():
    attempt={"model_requested":"deepseek-flash","model_returned":None,
        "started_at":"2026-09-11T00:59:00+00:00", "finished_at":"2026-09-11T01:01:00+00:00",
        "usage":{"input_tokens":1000000,"cache_hit_tokens":0,"cache_miss_tokens":1000000,"output_tokens":1000000}}
    assert price_attempt(attempt)==("5.000000","10.000000")


def test_no_call_cost_and_error_usage_are_explicit():
    tracker=CostTracker();empty=tracker.summary()
    assert empty["total_cny"]=="0.000000" and empty["basis"]=="no_paid_calls"
    attempt=tracker.start("selection","deepseek-flash")
    tracker.finish(attempt,response=response({"prompt_tokens":10,"prompt_cache_hit_tokens":0,
        "prompt_cache_miss_tokens":10,"completion_tokens":2},status=500))
    assert tracker.summary()["model_calls"]==1 and tracker.summary()["complete"]
    assert attempt["status"]=="error" and attempt["request_id"]=="provider-request"


@pytest.mark.asyncio
async def test_concurrent_requests_and_compression_threads_have_isolated_accumulators():
    async def task(model):
        token=begin_tracking()
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r:response({"prompt_tokens":5,
                "completion_tokens":2},model=model))) as client:
                await tracked_async_post(client,"https://example.org",stage="selection",json={"model":model})
            def compression():
                with httpx.Client(transport=httpx.MockTransport(lambda r:response({"prompt_tokens":4,
                    "completion_tokens":2},model=model))) as client:
                    tracked_sync_post(client,"https://example.org",stage="theme_compression",json={"model":model})
            await asyncio.to_thread(compression)
            return current_tracker().summary()
        finally:end_tracking(token)
    flash,pro=await asyncio.gather(task("deepseek-flash"),task("deepseek-v4-pro"))
    assert flash["model_calls"]==pro["model_calls"]==2
    assert {a["model_requested"] for a in flash["attempts"]}=={"deepseek-flash"}
    assert {a["model_requested"] for a in pro["attempts"]}=={"deepseek-v4-pro"}
    assert current_tracker() is None


@pytest.mark.asyncio
async def test_tool_local_errors_include_zero_cost():
    from scholartrace.api.mcp_server import safe_tool
    @safe_tool
    async def failure(): raise ValueError("local invalid input")
    result=json.loads(await failure())
    assert result["error"]["code"]=="internal_error"
    assert result["cost"]["model_calls"]==0 and result["cost"]["complete"]
