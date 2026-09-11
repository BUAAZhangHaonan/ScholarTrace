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
    assert seen[0]["thinking"]=={"type":"disabled"}
    assert seen[0]["messages"][-1]["content"]==brief


def test_truncated_compression_is_not_used_as_complete_query(monkeypatch):
    import scholartrace.config as config
    monkeypatch.setattr(config,"get_settings",lambda:Settings(_env_file=None,deepseek_api_key="test"))
    def post(client,url,**kwargs):
        return httpx.Response(200,request=httpx.Request("POST",url),json={"choices":[{"finish_reason":"length","message":{"content":"partial thought"}}]})
    monkeypatch.setattr("scholartrace.services.costs.tracked_sync_post",post)
    assert _compress_with_llm("mandatory domain; exclude ordinary baseline")==None


def test_scope_precedes_selection_and_does_not_require_filling_quota():
    from scholartrace.deepxiv.agent import DeepXivAgent
    prompt=DeepXivAgent.build_stage2_prompt(3)
    assert prompt.index("ORIGINAL research brief") < prompt.index("Compare only eligible")
    assert "hard selection constraints" in prompt and "Return zero selected" in prompt


def test_coarse_ranking_does_not_drop_once_mentioned_required_object():
    from scholartrace.models.schemas import Theme,Work
    from scholartrace.services.ranking import _relevance_scores
    theme=Theme(document_text="Study visual grounding recognition in multimodal models",parsed_topics=["models"])
    works=[Work(title="Models",abstract="General models"),Work(title="Visual grounding",abstract="Recognition in multimodal models")]
    values=_relevance_scores(works,theme)
    assert values[1]>values[0]
