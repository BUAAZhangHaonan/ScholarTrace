import json
import httpx
from scholartrace.config import Settings
from scholartrace.services.theme_parser import _compress_with_llm


def test_compression_receives_tail_constraints_and_flash(monkeypatch):
    import scholartrace.services.theme_parser as parser
    import scholartrace.config as config
    monkeypatch.setattr(config,"get_settings",lambda:Settings(_env_file=None,deepseek_api_key="test",llm_compression_model="deepseek-flash"))
    seen=[]
    def post(client,url,*,stage,**kwargs):
        seen.append(kwargs["json"])
        return httpx.Response(200,request=httpx.Request("POST",url),json={"choices":[{"message":{"content":"focused query"}}]})
    monkeypatch.setattr("scholartrace.services.costs.tracked_sync_post",post)
    brief="background "*600+"EXCLUDE clinical diagnosis; only model inference uncertainty"
    assert _compress_with_llm(brief)=="focused query"
    assert seen[0]["model"]=="deepseek-flash"
    assert seen[0]["messages"][-1]["content"]==brief
