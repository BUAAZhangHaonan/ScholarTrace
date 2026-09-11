#!/usr/bin/env python3
"""Repeatable MCP acceptance/stress probe. Offline by default; live requires --allow-paid."""
from __future__ import annotations
import argparse, asyncio, json, os, statistics, tempfile, time
from collections import Counter
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

CASES = [
    "Find work on factual uncertainty and hallucination in language model inference. Exclude clinical diagnosis and generic software downloads.",
    "Find research on small-instance segmentation evaluation: matching rules, boundary errors, and metric aggregation. Exclude product advertisements.",
    "Find methods for neural radiance field rendering from sparse camera views. Distinguish geometry estimation from image quality; exclude text-only language models.",
]


def validate(payload, limit):
    errors=[]
    # A well-formed cost record is not evidence that the requested operation completed.
    # Partial coverage is a valid degraded result; failed, interrupted, missing,
    # or unrecognized operation states must never turn the stress command green.
    if payload.get("error") or payload.get("status") not in {"success", "partial"}:
        errors.append("operation_failed_or_unresolved")
    cost=payload.get("cost",{})
    if cost.get("schema_version")!="mcp.cost.v1": errors.append("missing_cost_contract")
    papers=payload.get("papers",[])
    if len(papers)>limit: errors.append("final_limit_exceeded")
    ids=[p.get("paper_id") for p in papers]
    if any(not i for i in ids) or len(set(ids))!=len(ids): errors.append("invalid_or_duplicate_identity")
    if any(not (p.get("doi") or p.get("arxiv_id") or p.get("canonical_url")) for p in papers): errors.append("unresolved_public_identity")
    ranks=[p.get("agent_rank") for p in papers if p.get("agent_rank") is not None]
    if len(ranks)!=len(set(ranks)): errors.append("duplicate_rank")
    if cost.get("unknown_calls",0) and cost.get("complete"): errors.append("unknown_cost_marked_complete")
    return errors


def summarize(rows, *, mode, concurrency):
    latencies=sorted(row["seconds"] for row in rows)
    statuses=Counter(row["status"] for row in rows)
    costs=[row.get("cost") for row in rows]
    lower=sum((Decimal(c.get("lower_cny") or "0") for c in costs if c),Decimal(0))
    unknown=any(not c or c.get("upper_cny") is None for c in costs)
    upper=None if unknown else sum((Decimal(c["upper_cny"]) for c in costs),Decimal(0))
    groups={}
    for row in rows: groups.setdefault(row["request_id"],[]).append(row)
    return {"mode":mode,"concurrency":concurrency,"requests":len(rows),"unique_request_ids":len(groups),
        "status_counts":dict(statuses),"latency_seconds":{"p50":statistics.median(latencies),"p95":latencies[max(0,__import__("math").ceil(.95*len(latencies))-1)]},
        "cost":{"currency":"CNY","lower_cny":str(lower),"upper_cny":str(upper) if upper is not None else None,"complete":not unknown,
            "model_calls":sum(c.get("model_calls",0) for c in costs if c),"unknown_calls":sum(c.get("unknown_calls",0) for c in costs if c)},
        "same_id_replay":{"reused_returns":sum(bool(c and c.get("reused_result")) for c in costs),
            "duplicate_charged_results":sum(max(0,sum(bool(r.get("cost") and r["cost"].get("model_calls")) for r in group)-1) for group in groups.values())},
        "semantic_contract_errors":sum(len(row["contract_errors"]) for row in rows),
        "scientific_quality":"not established by automated invariants; inspect candidate relevance and rationale",
        "results":rows}


async def run(args):
    semaphore=asyncio.Semaphore(args.concurrency)
    from scholartrace.services.query_requests import execute_query
    from scholartrace.services.costs import current_tracker
    with tempfile.TemporaryDirectory(prefix="scholartrace-stress-") as temp:
        storage=SimpleNamespace(db_path=Path(temp)/"requests.db")
        async def call(index):
            request_id=f"{args.run_id}.{index}"
            inputs={"theme_document":args.theme if args.theme else CASES[index%len(CASES)],"final_limit":args.final_limit,"agent_candidate_limit":args.candidates,"request_id":request_id}
            async with semaphore:
                started=time.monotonic()
                try:
                    if args.live:
                        from mcp import ClientSession
                        from mcp.client.sse import sse_client
                        from scholartrace.config import get_settings
                        token=os.environ.get("SCHOLARTRACE_ACCESS_TOKEN") or get_settings().access_token
                        headers={"Authorization":"Bearer "+token} if token else {}
                        async with sse_client(args.url,headers=headers,sse_read_timeout=args.timeout) as (reader,writer):
                            async with ClientSession(reader,writer) as session:
                                await session.initialize()
                                raw=await session.call_tool("query",inputs)
                                payload=json.loads("".join(block.text for block in raw.content if getattr(block,"type",None)=="text"))
                    else:
                        async def action():
                            import httpx
                            attempt=current_tracker().start("selection","deepseek-flash")
                            await asyncio.sleep(.015)
                            response=httpx.Response(200,json={"model":"deepseek-flash","usage":{"prompt_tokens":100,"prompt_cache_hit_tokens":20,"prompt_cache_miss_tokens":80,"completion_tokens":20}})
                            current_tracker().finish(attempt,response=response)
                            return json.dumps({"status":"partial" if index%3==1 else "success","papers":[{"paper_id":f"theme:paper-{index}","arxiv_id":"2601.12345","canonical_url":"https://arxiv.org/abs/2601.12345","agent_rank":1,"title":"Offline fixture; not a scientific finding"}]})
                        payload=json.loads(await execute_query(storage,request_id,inputs,action))
                    return {"request_id":request_id,"seconds":round(time.monotonic()-started,4),"status":payload.get("status","failed" if payload.get("error") else "success"),
                        "cost":payload.get("cost"),"contract_errors":validate(payload,args.final_limit),
                        "papers":[{key:p.get(key) for key in ("paper_id","title","canonical_url","agent_rank","rationale")} for p in payload.get("papers",[])],
                        "selection_origin":payload.get("selection_origin")}
                except Exception as exc:
                    return {"request_id":request_id,"seconds":round(time.monotonic()-started,4),"status":"transport_error","cost":None,"error_code":type(exc).__name__,"contract_errors":["response_unavailable; retry same request_id to recover"]}
        rows=await asyncio.gather(*(call(index) for index in range(args.unique) for _ in range(args.repeats)))
    report=summarize(rows,mode="live" if args.live else "offline_fixture",concurrency=args.concurrency)
    if not args.live: report["cost_note"]="Synthetic response usage; no external calls or real charge."
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live",action="store_true");parser.add_argument("--allow-paid",action="store_true")
    parser.add_argument("--url",default="http://127.0.0.1:8002/sse")
    parser.add_argument("--run-id",required=True);parser.add_argument("--unique",type=int,default=6)
    parser.add_argument("--repeats",type=int,default=2);parser.add_argument("--concurrency",type=int,default=8)
    parser.add_argument("--final-limit",type=int,default=1);parser.add_argument("--candidates",type=int,default=20)
    parser.add_argument("--theme-file",type=Path)
    parser.add_argument("--timeout",type=float,default=600);parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    args.theme=args.theme_file.read_text(encoding="utf-8") if args.theme_file else None
    if args.live and not args.allow_paid: parser.error("live requests require --allow-paid")
    if min(args.unique,args.repeats,args.concurrency,args.final_limit,args.candidates)<1:parser.error("counts must be positive")
    if len(args.run_id)>180:parser.error("run-id must be at most 180 characters")
    result=asyncio.run(run(args));text=json.dumps(result,ensure_ascii=False,indent=2)
    if args.output:args.output.write_text(text+"\n",encoding="utf-8")
    print(text)
    return 1 if result["semantic_contract_errors"] or result["same_id_replay"]["duplicate_charged_results"] else 0

if __name__=="__main__":raise SystemExit(main())
