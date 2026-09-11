import importlib.util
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
