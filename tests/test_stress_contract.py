import importlib.util
import pytest
from pathlib import Path
spec=importlib.util.spec_from_file_location("stress_scholartrace",Path(__file__).parents[1]/"scripts/stress_scholartrace.py")
stress=importlib.util.module_from_spec(spec);spec.loader.exec_module(stress)


def test_stress_summary_keeps_unknown_cost_and_flags_duplicate_purchases():
    known={"lower_cny":"0.2","upper_cny":"0.3","model_calls":1,"unknown_calls":0}
    rows=[{"request_id":"same","seconds":1,"status":"partial","cost":known,"contract_errors":[]},
          {"request_id":"same","seconds":2,"status":"success","cost":known,"contract_errors":[]},
          {"request_id":"unknown","seconds":3,"status":"transport_error","cost":None,"contract_errors":["unknown"]}]
    result=stress.summarize(rows,mode="test",concurrency=3)
    assert result["cost"]["upper_cny"] is None and not result["cost"]["complete"]
    assert result["same_id_replay"]["duplicate_charged_results"]==1
    assert result["latency_seconds"]=={"p50":2,"p95":3}


@pytest.mark.parametrize("status,expected", [
    ("success",0),("partial",0),("failed",1),("interrupted",1),
    ("error",1),("retrieval_failed",1),("timeout",1),("transport_error",1),
    ("unknown",1),(None,1),
])
def test_main_exit_status_checks_operation_even_with_valid_cost_and_empty_papers(monkeypatch,status,expected,capsys):
    cost={"schema_version":"mcp.cost.v1","lower_cny":"0","upper_cny":"0", "complete":True,"model_calls":0,"unknown_calls":0}
    payload={"status":status,"cost":cost,"papers":[]}
    async def fake_run(args):
        return stress.summarize([{"request_id":"one","seconds":1,"status":status,"cost":cost,"contract_errors":stress.validate(payload,3)}],mode="live",concurrency=1)
    monkeypatch.setattr(stress,"run",fake_run)
    monkeypatch.setattr("sys.argv",["stress_scholartrace.py","--live","--allow-paid","--run-id","test"])
    assert stress.main()==expected
    capsys.readouterr()


def test_explicit_error_overrides_success_label():
    payload={"status":"success","papers":[],"cost":{"schema_version":"mcp.cost.v1"},"error":{"code":"failed"}}
    assert "operation_failed_or_unresolved" in stress.validate(payload,3)
