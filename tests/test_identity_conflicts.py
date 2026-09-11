from scholartrace.services.dedup import deduplicate_candidates
from scholartrace.models.schemas import RawCandidate


def test_fuzzy_titles_cannot_merge_conflicting_identifiers_including_transitive_bridges():
    candidates=[RawCandidate(title="Controlled Visual Hallucination",year=2026,doi="10.1/a"),
        RawCandidate(title="Controlled Visual Hallucinations",year=2026),
        RawCandidate(title="Controlled Visual Hallucination",year=2026,doi="10.1/b")]
    result=deduplicate_candidates(candidates)
    assert len(result)==2 and {r.doi for r in result}=={"10.1/a","10.1/b"}
