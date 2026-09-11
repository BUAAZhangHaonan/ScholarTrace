"""Durable query identities: repeat/wait/recover without buying another generation."""
from __future__ import annotations
import asyncio
import json
import sqlite3
from pathlib import Path
from uuid import uuid4
from scholartrace.services.costs import CostTracker,begin_tracking,end_tracking,current_tracker,now

_INFLIGHT = {}
_LOCK = asyncio.Lock()


class QueryRequests:
    def __init__(self,storage):
        self.path=str(Path(storage.db_path).resolve())
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS query_requests (
                request_id TEXT PRIMARY KEY,input_json TEXT NOT NULL,state TEXT NOT NULL,
                cost_json TEXT NOT NULL,result_json TEXT,updated_at TEXT NOT NULL,partial_json TEXT)""")
            columns={row[1] for row in db.execute("PRAGMA table_info(query_requests)")}
            if "partial_json" not in columns:
                db.execute("ALTER TABLE query_requests ADD COLUMN partial_json TEXT")
    def connect(self):
        db=sqlite3.connect(self.path,timeout=30);db.row_factory=sqlite3.Row;return db
    def claim(self,request_id,inputs):
        encoded=json.dumps(inputs,sort_keys=True,ensure_ascii=False)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT * FROM query_requests WHERE request_id=?",(request_id,)).fetchone()
            if row:
                if row["input_json"]!=encoded: raise ValueError("request_id_reused_with_different_input")
                return dict(row)
            db.execute("INSERT INTO query_requests (request_id,input_json,state,cost_json,result_json,updated_at) VALUES (?,?,?, ?,NULL,?)",
                (request_id,encoded,"running",json.dumps(CostTracker().summary()),now()))
    def update_cost(self,request_id,cost):
        with self.connect() as db:
            db.execute("UPDATE query_requests SET cost_json=?,updated_at=? WHERE request_id=?",
                (json.dumps(cost),now(),request_id))
    def partial(self,request_id,value):
        with self.connect() as db:
            db.execute("UPDATE query_requests SET partial_json=?,updated_at=? WHERE request_id=?",
                (json.dumps(value,ensure_ascii=False),now(),request_id))
    def finish(self,request_id,result):
        with self.connect() as db:
            db.execute("UPDATE query_requests SET state='completed',cost_json=?,result_json=?,updated_at=? WHERE request_id=?",
                (json.dumps(result["cost"]),json.dumps(result,ensure_ascii=False),now(),request_id))


def _reuse(result):
    value=dict(result)
    value["original_cost"]=value.get("original_cost",value.get("cost"))
    value["cost"]=CostTracker().summary(reused=True)
    return json.dumps(value,ensure_ascii=False)


async def execute_query(storage,request_id,inputs,action):
    request_id=request_id or str(uuid4())
    if not isinstance(request_id,str) or not request_id.strip() or len(request_id)>200:
        raise ValueError("invalid_request_id")
    repository=QueryRequests(storage);key=(repository.path,request_id)
    async with _LOCK:
        old=repository.claim(request_id,inputs)
        if old and old["result_json"]:
            return _reuse(json.loads(old["result_json"]))
        task=_INFLIGHT.get(key)
        owner=old is None
        if task is None and old:
            # A prior process may have sent a paid request. Recover the audit,
            # never infer it was unsent or issue another generation implicitly.
            return _reuse({"request_id":request_id,"status":"interrupted","papers":[],
                "errors":["Previous process outcome is unresolved; this request ID will not be reissued."],
                "recovered_material":json.loads(old["partial_json"]) if old.get("partial_json") else None,
                "cost":json.loads(old["cost_json"])})
        if task is None:
            async def work():
                tracker=CostTracker();tracker.on_update=lambda cost:repository.update_cost(request_id,cost)
                tracker.on_partial=lambda value:repository.partial(request_id,value)
                token=begin_tracking(tracker)
                try:
                    try: result=json.loads(await action())
                    except Exception as exc:
                        result={"request_id":request_id,"status":"failed","papers":[],
                            "error":{"code":"internal_error","error_type":type(exc).__name__,"message":"Query failed; retained attempt accounting.","retryable":False}}
                    result["request_id"]=request_id;result["cost"]=tracker.summary()
                    repository.finish(request_id,result)
                    return result
                finally:
                    end_tracking(token)
                    _INFLIGHT.pop(key,None)
            task=asyncio.create_task(work());_INFLIGHT[key]=task
    result=await asyncio.shield(task)
    return json.dumps(result,ensure_ascii=False) if owner else _reuse(result)


def checkpoint_material(value):
    """Persist retrieval material independently of a later paid selection outcome."""
    callback=getattr(current_tracker(), "on_partial", None)
    if callback: callback(value)
