import pytest
from scholartrace.models.selection import validate_selection
from scholartrace.models.schemas import Work
from scholartrace.services.retrieval import _collect_selection_works


def item(index=0, **changes):
    return dict(index=index, selected=True, final_rank=index+1, relevance=8.0, reason="Relevant evidence", **changes)


@pytest.mark.parametrize("change", [dict(selected="false"), dict(index=True), dict(index=4),
    dict(relevance="8"), dict(relevance=float("nan")), dict(relevance=11), dict(final_rank=None),
    dict(final_rank="1"), dict(reason="")])
def test_invalid_selection_is_rejected(change):
    value=item(); value.update(change)
    with pytest.raises(ValueError): validate_selection([value], 2)


def test_duplicate_indices_and_selected_ranks_are_rejected():
    with pytest.raises(ValueError): validate_selection([item(), item()], 2)
    other=item(1); other["final_rank"]=1
    with pytest.raises(ValueError): validate_selection([item(), other], 2)


def test_rejected_papers_are_not_selected_even_if_high_scored():
    rejected=item(1); rejected.update(selected=False, final_rank=None, relevance=10.0)
    scored, selected = _collect_selection_works([rejected,item()], [Work(title="keep"),Work(title="reject")])
    assert len(scored)==2 and [work.title for work in selected]==["keep"]


@pytest.mark.asyncio
async def test_batched_selection_globally_orders_candidates_without_equal_batch_quotas(monkeypatch):
    from scholartrace.services.retrieval import _batched_select_papers
    from scholartrace.services.prompt_budget import PromptBudget
    from scholartrace.services.timing import PipelineTimer
    monkeypatch.setattr(PromptBudget, "pack_items", lambda self, items, **kw: [items[:1],items[1:]])
    class Agent:
        async def select_papers(self,papers,question,*,max_select,system_prompt):
            assert max_select == 2
            return [dict(index=i, selected=True, final_rank=i+1, relevance=p["score"],reason="fit")
                    for i,p in enumerate(papers)]
    result=await _batched_select_papers(Agent(),[{"title":"early","score":5.0},
        {"title":"later best","score":10.0},{"title":"later second","score":9.0}],
        "question","prompt",10000,2,PipelineTimer("test"))
    assert [p["index"] for p in result]==[1,2,0]
    assert [p["final_rank"] for p in result]==[1,2,3]
