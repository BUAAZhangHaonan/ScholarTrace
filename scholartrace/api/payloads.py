from __future__ import annotations

from typing import Any, Iterable
from urllib.parse import urlsplit, parse_qsl

from scholartrace.models.schemas import Work


_SENSITIVE_KEYS = {"source_provenance", "pdf_url", "html_url", "oa_url", "local_path"}


def _access_status_value(value: Any) -> str:
    return value.value if hasattr(value, "value") else str(value)


def _redact_sensitive_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _redact_sensitive_fields(item)
            for key, item in value.items()
            if key not in _SENSITIVE_KEYS
        }
    if isinstance(value, list):
        return [_redact_sensitive_fields(item) for item in value]
    return value


def _public_pdf_url(value: str | None) -> str | None:
    if not value: return None
    try:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            return None
        if any(any(secret in key.lower() for secret in ("token", "key", "signature", "credential", "secret")) for key, _ in parse_qsl(parsed.query)):
            return None
        return value
    except ValueError:
        return None


def public_identifiers(work: Work | Any) -> dict[str, Any]:
    doi = work.doi.removeprefix("https://doi.org/").removeprefix("http://doi.org/") if work.doi else None
    canonical = ("https://arxiv.org/abs/" + work.arxiv_id if work.arxiv_id else
                 "https://doi.org/" + doi if doi else
                 "https://openreview.net/forum?id=" + work.openreview_id if work.openreview_id else None)
    return {"doi": doi, "arxiv_id": work.arxiv_id, "openalex_id": work.openalex_id,
            "s2_id": work.s2_id, "dblp_key": work.dblp_key, "openreview_id": work.openreview_id,
            "canonical_url": canonical, "pdf_url": _public_pdf_url(getattr(work,"pdf_url",None))}


def public_work_payload(work: Work | Any) -> dict[str, Any]:
    payload = {
        "id": work.id,
        "doi": work.doi,
        "arxiv_id": work.arxiv_id,
        "openalex_id": work.openalex_id,
        "s2_id": work.s2_id,
        "dblp_key": work.dblp_key,
        "openreview_id": work.openreview_id,
        "title": work.title,
        "authors": work.authors,
        "year": work.year,
        "venue": work.venue,
        "abstract": work.abstract,
        "relevance_score": work.relevance_score,
        "recency_score": work.recency_score,
        "influence_score": work.influence_score,
        "venue_score": work.venue_score,
        "composite_score": work.composite_score,
        "agent_score": work.agent_score,
        "agent_rank": work.agent_rank,
        "agent_rationale": work.agent_rationale,
        "fulltext_available": work.fulltext_available,
        "access_status": _access_status_value(work.access_status),
        "citation_count": work.citation_count,
        "reference_count": work.reference_count,
        "created_at": work.created_at.isoformat() if work.created_at else None,
        "updated_at": work.updated_at.isoformat() if work.updated_at else None,
    }
    payload.update(public_identifiers(work))
    # REST/export metadata keeps its existing redaction contract; MCP query opts into public PDF links.
    payload.pop("pdf_url", None)
    return payload

def public_work_list_payload(works: Iterable[Work | Any]) -> list[dict[str, Any]]:
    return [public_work_payload(work) for work in works]


def theme_export_json_payload(theme: Any, works: Iterable[Work | Any]) -> dict[str, Any]:
    paper_list = public_work_list_payload(works)
    return {
        "theme": theme.model_dump(),
        "papers": paper_list,
    }


def deepxiv_search_payload(candidates: Iterable[Any]) -> dict[str, Any]:
    papers: list[dict[str, Any]] = []
    for candidate in candidates:
        papers.append(
            {
                "title": candidate.title,
                "authors": candidate.authors,
                "year": candidate.year,
                "abstract": candidate.abstract,
                "arxiv_id": candidate.arxiv_id,
                "doi": candidate.doi,
                "citation_count": candidate.citation_count,
            }
        )
    return {"total": len(papers), "papers": papers}


def deepxiv_summary_payload(
    arxiv_id: str,
    metadata: dict[str, Any] | None,
    brief: dict[str, Any] | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"arxiv_id": arxiv_id}
    if metadata is not None:
        payload["metadata"] = _redact_sensitive_fields(metadata)
    if brief is not None:
        payload["brief"] = _redact_sensitive_fields(brief)
    return payload
