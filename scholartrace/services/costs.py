"""Request-local provider API usage accounting; estimates are never invoices."""
from __future__ import annotations
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from zoneinfo import ZoneInfo
import asyncio

_ACTIVE = ContextVar("scholartrace_costs", default=None)
PRICE_VERSION = "deepseek-cny-2026-09-12"
RATES = {"deepseek-flash": ((".02","1","4"),(".04","2","8")),
         "deepseek-v4-pro": ((".15","4.5","13.5"),(".30","9","27"))}
FIELDS = ("input_tokens","cache_hit_tokens","cache_miss_tokens","output_tokens")


def now(): return datetime.now(timezone.utc).isoformat()


def money(value, upper=False):
    return str(value.quantize(Decimal(".000001"), rounding=ROUND_CEILING if upper else ROUND_FLOOR))


def normalize_usage(raw):
    raw = raw if isinstance(raw,dict) else {}
    mapping={"input_tokens":"prompt_tokens", "cache_hit_tokens":"prompt_cache_hit_tokens",
             "cache_miss_tokens":"prompt_cache_miss_tokens", "output_tokens":"completion_tokens"}
    return {field: raw.get(key) if type(raw.get(key)) is int and raw[key]>=0 else None
            for field,key in mapping.items()}


def _peak(moment):
    local=moment.astimezone(ZoneInfo("Asia/Shanghai"))
    return local.weekday()<5 and (9<=local.hour<12 or 14<=local.hour<18)


def price_attempt(attempt):
    model=attempt.get("model_returned") or attempt["model_requested"]
    usage=attempt["usage"]
    if model not in RATES or usage["input_tokens"] is None or usage["output_tokens"] is None:
        return None,None
    total,out=usage["input_tokens"],usage["output_tokens"]
    hit,miss=usage["cache_hit_tokens"],usage["cache_miss_tokens"]
    if hit is not None and miss is None and hit<=total: miss=total-hit
    if miss is not None and hit is None and miss<=total: hit=total-miss
    if hit is not None and miss is not None and hit+miss!=total: return None,None
    start=datetime.fromisoformat(attempt["started_at"])
    end=datetime.fromisoformat(attempt["finished_at"] or now())
    periods={_peak(start),_peak(end)}
    cursor=start.replace(minute=0,second=0,microsecond=0)+timedelta(hours=1)
    while cursor<end and len(periods)<2:
        periods.add(_peak(cursor)); cursor+=timedelta(hours=1)
    lows,highs=[],[]
    for peak in periods:
        h,m,o=map(Decimal,RATES[model][int(peak)])
        if hit is None or miss is None:
            low=Decimal(total)*h+Decimal(out)*o
            high=Decimal(total)*m+Decimal(out)*o
        else: low=high=Decimal(hit)*h+Decimal(miss)*m+Decimal(out)*o
        lows.append(low/1_000_000); highs.append(high/1_000_000)
    return money(min(lows)),money(max(highs),True)


class CostTracker:
    def __init__(self): self.attempts=[]; self.on_update=None
    def _changed(self):
        if self.on_update: self.on_update(self.summary())
    def start(self,stage,model):
        attempt={"stage":stage,"model_requested":model,"model_returned":None,"request_id":None,
            "status":"unknown","started_at":now(),"finished_at":None,"usage":dict.fromkeys(FIELDS),
            "lower_cny":None,"upper_cny":None,"error_code":None}
        self.attempts.append(attempt); self._changed(); return attempt
    def finish(self,attempt,*,response=None,error=None):
        attempt["finished_at"]=now()
        if response is not None:
            try: data=response.json()
            except (ValueError,TypeError): data={}
            data=data if isinstance(data,dict) else {}
            attempt["model_returned"]=data.get("model") if isinstance(data.get("model"),str) else None
            attempt["request_id"]=data.get("id") or response.headers.get("x-request-id")
            attempt["usage"]=normalize_usage(data.get("usage"))
            business=data.get("error")
            attempt["status"]="error" if response.status_code>=400 or business else "success"
            if business: attempt["error_code"]=str(business.get("code","provider_error") if isinstance(business,dict) else "provider_error")[:80]
            elif response.status_code>=400: attempt["error_code"]="HTTP_"+str(response.status_code)
        elif error is not None:
            attempt["status"]="cancelled" if isinstance(error,asyncio.CancelledError) else "unknown"
            attempt["error_code"]=type(error).__name__
        attempt["lower_cny"],attempt["upper_cny"]=price_attempt(attempt)
        self._changed()
    def summary(self,reused=False):
        unknown=sum(a["upper_cny"] is None for a in self.attempts)
        lower=sum((Decimal(a["lower_cny"] or "0") for a in self.attempts),Decimal(0))
        upper=None if unknown else sum((Decimal(a["upper_cny"]) for a in self.attempts),Decimal(0))
        return {"schema_version":"mcp.cost.v1","currency":"CNY","scope":"provider_api_only",
            "basis":"estimated_usage" if self.attempts else "no_paid_calls",
            "total_cny":money(lower) if upper is not None and lower==upper else None,
            "lower_cny":money(lower),"upper_cny":money(upper,True) if upper is not None else None,
            "complete":not unknown,"model_calls":len(self.attempts),"unknown_calls":unknown,
            "attempts":[dict(a) for a in self.attempts],"reused_result":reused,
            "price_version":PRICE_VERSION,"price_source":"https://api-docs.deepseek.com/zh-cn/quick_start/pricing/"}


def current_tracker(): return _ACTIVE.get()
def begin_tracking(tracker=None): return _ACTIVE.set(tracker or CostTracker())
def end_tracking(token): _ACTIVE.reset(token)


async def tracked_async_post(client,url,*,stage,**kwargs):
    tracker=current_tracker()
    if tracker is None: return await client.post(url,**kwargs)
    attempt=tracker.start(stage,(kwargs.get("json") or {}).get("model","unknown"))
    try: response=await client.post(url,**kwargs)
    except BaseException as exc:
        tracker.finish(attempt,error=exc); raise
    tracker.finish(attempt,response=response); return response


def tracked_sync_post(client,url,*,stage,**kwargs):
    tracker=current_tracker()
    if tracker is None: return client.post(url,**kwargs)
    attempt=tracker.start(stage,(kwargs.get("json") or {}).get("model","unknown"))
    try: response=client.post(url,**kwargs)
    except BaseException as exc:
        tracker.finish(attempt,error=exc); raise
    tracker.finish(attempt,response=response); return response
