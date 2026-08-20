from __future__ import annotations

from scholartrace.services.prompt_budget import PromptBudget


def test_trim_messages_hard_case_stays_under_budget():
    budget = PromptBudget(
        model_context_tokens=500,
        response_headroom_tokens=70,
        tool_headroom_tokens=70,
        message_overhead_tokens=40,
    )
    messages = [
        {"role": "system", "content": "S" * 120},
        {"role": "user", "content": "U" * 400},
        {"role": "assistant", "content": "A" * 500},
    ]

    trimmed = budget.trim_messages(messages, preserve=1)

    assert trimmed[0]["role"] == "system"
    assert len(trimmed) == 2
    assert budget.estimate_messages(trimmed) <= budget.max_input_tokens


def test_trim_messages_equivalence_with_old_implementation():
    """New incremental trimming must match the old O(n^2) algorithm exactly."""
    import random

    def old_trim(self, messages, *, preserve=1):
        if preserve >= len(messages):
            return messages
        fixed_messages = messages[:preserve]
        rolling_messages = messages[preserve:]
        trimmed = fixed_messages + rolling_messages
        while (
            len(trimmed) > preserve + 1
            and self.estimate_messages(trimmed) > self.max_input_tokens
        ):
            trimmed = trimmed[:preserve] + trimmed[preserve + 1 :]
        if self.estimate_messages(trimmed) <= self.max_input_tokens:
            return trimmed
        mutable = [dict(m) for m in trimmed]
        for index in range(len(mutable) - 1, -1, -1):
            if self.estimate_messages(mutable) <= self.max_input_tokens:
                break
            reserved = sum(
                self._message_noncontent_cost(m)
                + (self.estimate_text(str(m.get("content", ""))) if idx != index else 0)
                for idx, m in enumerate(mutable)
            )
            allowed = max(0, self.max_input_tokens - reserved)
            mutable[index]["content"] = self.truncate_text(
                str(mutable[index].get("content", "")), allowed
            )
        while (
            len(mutable) > preserve
            and self.estimate_messages(mutable) > self.max_input_tokens
        ):
            mutable = mutable[:preserve] + mutable[preserve + 1 :]
        if self.estimate_messages(mutable) <= self.max_input_tokens:
            return mutable
        for index in range(len(mutable) - 1, -1, -1):
            mutable[index]["content"] = ""
            if self.estimate_messages(mutable) <= self.max_input_tokens:
                return mutable
        return mutable[:1] if mutable else []

    rng = random.Random(42)
    for trial in range(200):
        budget = PromptBudget(
            model_context_tokens=rng.choice([400, 2000, 5000]),
            response_headroom_tokens=100,
            tool_headroom_tokens=100,
            message_overhead_tokens=rng.choice([4, 24]),
        )
        n = rng.randint(2, 12)
        messages = [
            {
                "role": rng.choice(["system", "user", "assistant"]),
                "content": "x" * rng.randint(0, 3000),
            }
            for _ in range(n)
        ]
        preserve = rng.randint(0, n - 1)
        got = budget.trim_messages(messages, preserve=preserve)
        want = old_trim(budget, messages, preserve=preserve)
        assert got == want, f"trial={trial} preserve={preserve}"
        assert budget.estimate_messages(got) == budget.estimate_messages(want)
