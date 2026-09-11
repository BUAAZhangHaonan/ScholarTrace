"""Typed scientific selection results, independent of provider response order."""
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator


class SelectionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: StrictInt = Field(ge=0)
    selected: StrictBool
    final_rank: StrictInt | None = Field(default=None, ge=1)
    relevance: float = Field(strict=True, ge=0, le=10, allow_inf_nan=False)
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def selected_requires_rank(self):
        if self.selected and self.final_rank is None:
            raise ValueError("selected_requires_final_rank")
        return self


def validate_selection(results, paper_count):
    if not isinstance(results, list):
        raise ValueError("selection_requires_list")
    parsed = [SelectionItem.model_validate(item) for item in results]
    indices = [item.index for item in parsed]
    ranks = [item.final_rank for item in parsed if item.selected]
    if len(indices) != len(set(indices)) or any(index >= paper_count for index in indices):
        raise ValueError("selection_index_invalid_or_duplicate")
    if len(ranks) != len(set(ranks)):
        raise ValueError("selection_rank_duplicate")
    return [item.model_dump() for item in parsed]
