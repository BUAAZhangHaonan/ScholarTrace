"""FastAPI REST API for ScholarTrace.

Includes DeepXiv integration endpoints for:
- /deepxiv/search — arXiv search via DeepXiv
- /deepxiv/papers/{arxiv_id}/summary — paper metadata and TLDR
- /deepxiv/papers/{arxiv_id}/fulltext — full paper text
- /deepxiv/agent/filter — agent-filtered paper search
"""

from __future__ import annotations

import hashlib

import asyncio
import logging

from fastapi import BackgroundTasks, FastAPI, Form, HTTPException, Query, Request
from typing import Any
from fastapi.responses import PlainTextResponse
from contextlib import asynccontextmanager

from scholartrace.api.contracts import error_response, safe_http_exception_response
from scholartrace.api.payloads import (
    deepxiv_search_payload,
    deepxiv_summary_payload,
    public_work_list_payload,
    public_work_payload,
    theme_export_json_payload,
)
from scholartrace.api.security import (
    extract_access_token,
    is_valid_access_token,
    rest_auth_error_response,
)
from scholartrace.config import Settings, get_settings
from scholartrace.jobs.manager import JobManager
from scholartrace.models.schemas import RetrievalJob, Theme, Work
from scholartrace.services import runtime_limits
from scholartrace.services.storage import StorageService
from scholartrace.services.theme_parser import parse_theme

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application instance
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app):
    yield
    global _deepxiv_connector_rest, _deepxiv_agent_rest
    if _deepxiv_connector_rest is not None:
        await _deepxiv_connector_rest.close()
        _deepxiv_connector_rest = None
    if _deepxiv_agent_rest is not None:
        await _deepxiv_agent_rest.close()
        _deepxiv_agent_rest = None


app = FastAPI(title="ScholarTrace", version="0.1.0", lifespan=lifespan)

# Module-level singletons – initialised lazily on first request.
_storage: StorageService | None = None
_settings: Settings | None = None


def _get_storage() -> StorageService:
    global _storage, _settings
    if _storage is None:
        _settings = get_settings()
        _settings.data_dir.mkdir(parents=True, exist_ok=True)
        _storage = StorageService(_settings.db_path)
        stale = _storage.fail_stale_jobs()
        if stale:
            logger.warning("Marked %d stale job(s) as failed after restart", stale)
        _storage.init_db()
    return _storage


def _get_settings() -> Settings:
    _get_storage()  # ensures _settings is populated
    return _settings  # type: ignore[return-value]


def _client_budget_key(request: Request) -> str:
    token = extract_access_token(request.headers)
    if token:
        # Hash the token so raw secrets never sit in budget-map keys/logs.
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
        return f"token:{digest}"
    if request.client and request.client.host:
        return f"ip:{request.client.host}"
    return "local"


@app.middleware("http")
async def require_access_token(request: Request, call_next):
    settings = _get_settings()
    if request.url.path == "/health" or not settings.access_token:
        return await call_next(request)

    provided = extract_access_token(request.headers)
    if not is_valid_access_token(settings.access_token, provided):
        return rest_auth_error_response(request)

    return await call_next(request)


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException):
    return safe_http_exception_response(exc)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception):
    logger.exception("Unhandled REST exception", exc_info=exc)
    return error_response(
        500,
        "internal_error",
        "Internal server error",
        retryable=False,
    )


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "version": "0.1.0"}


# ---------------------------------------------------------------------------
# Themes
# ---------------------------------------------------------------------------
@app.post("/themes", response_model=Theme)
def create_theme(text: str = Form(...)) -> Theme:
    storage = _get_storage()
    theme = parse_theme(text)
    storage.save_theme(theme)
    return theme


# ---------------------------------------------------------------------------
# Retrieval jobs
# ---------------------------------------------------------------------------
@app.post("/retrieval/jobs", response_model=RetrievalJob)
async def create_retrieval_job(
    request: Request,
    background_tasks: BackgroundTasks,
    theme_id: str = Form(...),
) -> RetrievalJob:
    storage = _get_storage()
    settings = _get_settings()

    theme = storage.get_theme(theme_id)
    if theme is None:
        raise HTTPException(status_code=404, detail="Theme not found")

    job_manager = JobManager(storage)
    active = job_manager.get_active_job(theme_id)
    if active is not None:
        return active

    if storage.count_active_jobs() >= runtime_limits.RETRIEVAL_JOB_POLICY.concurrency:
        raise HTTPException(status_code=429, detail="Too many active retrieval jobs")

    try:
        async with runtime_limits.budget_manager.enforce(
            runtime_limits.RETRIEVAL_JOB_POLICY,
            _client_budget_key(request),
        ):
            job, created = job_manager.create_or_get_active_job(
                theme_id, return_created=True
            )
    except runtime_limits.RateLimitExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail=str(exc),
        ) from exc

    if not created:
        return job

    # Import here to avoid heavy module load at import time.
    from scholartrace.services.retrieval import run_retrieval

    async def _run_retrieval_background(theme_id: str, job_id: str) -> None:
        storage = _get_storage()
        job_manager = JobManager(storage)
        theme = storage.get_theme(theme_id)
        if theme is None:
            job_manager.fail_job(job_id, "Theme disappeared")
            return
        try:
            job_manager.start_job(job_id)
            works = await run_retrieval(theme, storage, settings)
            job_manager.complete_job(job_id, len(works), theme_id=theme_id, works=works)
        except Exception as exc:
            logger.exception("Background retrieval failed for job %s", job_id)
            job_manager.fail_job(job_id, str(exc))

    # FastAPI BackgroundTasks only supports sync callables, so we
    # wrap the async function with asyncio.run via a small helper.
    def _sync_wrapper() -> None:
        asyncio.run(_run_retrieval_background(theme_id, job.id))

    background_tasks.add_task(_sync_wrapper)

    return job


@app.get("/retrieval/jobs/{job_id}", response_model=RetrievalJob)
def get_job_status(job_id: str) -> RetrievalJob:
    storage = _get_storage()
    job = storage.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


# ---------------------------------------------------------------------------
# Papers
# ---------------------------------------------------------------------------
@app.get("/themes/{theme_id}/papers", response_model=list[dict[str, Any]])
def list_papers(
    theme_id: str,
    limit: int = Query(default=50, ge=1),
    offset: int = Query(default=0, ge=0),
) -> list[Work]:
    storage = _get_storage()
    theme = storage.get_theme(theme_id)
    if theme is None:
        raise HTTPException(status_code=404, detail="Theme not found")
    return public_work_list_payload(
        storage.list_works_by_theme(theme_id, limit, offset)
    )


@app.get("/papers/{paper_id}", response_model=dict[str, Any])
def get_paper(paper_id: str) -> dict[str, Any]:
    storage = _get_storage()
    work = storage.get_work(paper_id)
    if work is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    return public_work_payload(work)


@app.get("/papers/{paper_id}/sections")
def get_sections(paper_id: str) -> list[dict]:
    storage = _get_storage()
    work = storage.get_work(paper_id)
    if work is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    sections = storage.get_sections_by_work(paper_id)
    return [s.model_dump() for s in sections]


@app.get("/papers/{paper_id}/fulltext")
def get_fulltext(paper_id: str) -> dict:
    storage = _get_storage()
    work = storage.get_work(paper_id)
    if work is None:
        raise HTTPException(status_code=404, detail="Paper not found")

    from scholartrace.services.fulltext import read_cached_fulltext

    return read_cached_fulltext(work, storage, _get_settings())


@app.post("/papers/{paper_id}/fulltext/acquire")
async def acquire_fulltext_for_paper(request: Request, paper_id: str) -> dict:
    storage = _get_storage()
    work = storage.get_work(paper_id)
    if work is None:
        raise HTTPException(status_code=404, detail="Paper not found")

    from scholartrace.services.fulltext import acquire_fulltext, read_cached_fulltext

    try:
        async with runtime_limits.budget_manager.enforce(
            runtime_limits.FULLTEXT_ACQUIRE_POLICY,
            _client_budget_key(request),
        ):
            updated = await acquire_fulltext(work, storage, _get_settings())
    except runtime_limits.RateLimitExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return read_cached_fulltext(updated, storage, _get_settings())


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
@app.get("/themes/{theme_id}/export", response_model=None)
def export_theme(
    theme_id: str,
    format: str = Query(default="json"),
) -> dict | PlainTextResponse:
    storage = _get_storage()
    theme = storage.get_theme(theme_id)
    if theme is None:
        raise HTTPException(status_code=404, detail="Theme not found")

    works = storage.list_works_by_theme(theme_id, limit=10000, offset=0)

    if format == "json":
        return theme_export_json_payload(theme, works)

    if format == "markdown":
        theme_excerpt = theme.document_text[:80] if theme.document_text else theme.id
        lines: list[str] = []
        lines.append(f"# ScholarTrace Report: {theme_excerpt}")
        lines.append("")
        lines.append(f"## Papers ({len(works)} total)")
        lines.append("")
        for idx, w in enumerate(works, start=1):
            lines.append(f"### {idx}. {w.title or 'Untitled'}")
            lines.append(f"- Authors: {', '.join(w.authors) if w.authors else 'N/A'}")
            lines.append(f"- Year: {w.year or 'N/A'}")
            lines.append(f"- Venue: {w.venue or 'N/A'}")
            lines.append(f"- Score: {w.composite_score:.4f}")
            if w.abstract:
                lines.append(f"- Abstract: {w.abstract}")
            lines.append("---")
            lines.append("")
        return PlainTextResponse("\n".join(lines), media_type="text/markdown")

    raise HTTPException(
        status_code=400,
        detail="Unsupported format. Use 'json' or 'markdown'.",
    )


# ---------------------------------------------------------------------------
# DeepXiv endpoints
# ---------------------------------------------------------------------------
_deepxiv_connector_rest: Any | None = None
_deepxiv_agent_rest: Any | None = None


def _get_deepxiv_rest() -> Any:
    """Lazy-initialised DeepXivConnector singleton for REST API."""
    global _deepxiv_connector_rest
    if _deepxiv_connector_rest is None:
        from scholartrace.connectors.deepxiv_connector import DeepXivConnector

        _deepxiv_connector_rest = DeepXivConnector(settings=_get_settings())
    return _deepxiv_connector_rest


def _get_deepxiv_agent_rest() -> Any:
    """Lazy-initialised DeepXivAgent singleton for REST API."""
    global _deepxiv_agent_rest
    if _deepxiv_agent_rest is None:
        s = _get_settings()
        from scholartrace.deepxiv.agent import DeepXivAgent

        _deepxiv_agent_rest = DeepXivAgent(
            api_key=s.bigmodel_api_key,
            base_url=s.bigmodel_base_url,
            model=s.bigmodel_model,
            request_timeout_seconds=s.deepxiv_agent_http_timeout_seconds,
            total_timeout_seconds=s.deepxiv_agent_total_timeout_seconds,
            max_retries=s.deepxiv_agent_max_retries,
            retry_backoff_seconds=s.deepxiv_agent_retry_backoff_seconds,
            batch_size=s.deepxiv_agent_batch_size,
            fallback_top_k=s.deepxiv_agent_fallback_top_k,
        )
    return _deepxiv_agent_rest


@app.post("/deepxiv/search")
async def deepxiv_search(
    request: Request,
    query: str = Form(...),
    max_results: int = Form(default=20),
    search_mode: str = Form(default="hybrid"),
    categories: str = Form(default=""),
    authors: str = Form(default=""),
) -> dict:
    """Search arXiv papers via DeepXiv."""
    try:
        async with runtime_limits.budget_manager.enforce(
            runtime_limits.DEEPXIV_SEARCH_POLICY,
            _client_budget_key(request),
        ):
            connector = _get_deepxiv_rest()
            cat_list = [c.strip() for c in categories.split(",") if c.strip()] or None
            auth_list = [a.strip() for a in authors.split(",") if a.strip()] or None

            candidates = await connector.search(
                query,
                max_results=min(max_results, 200),
                search_mode=search_mode,
                categories=cat_list,
                authors=auth_list,
            )
    except runtime_limits.RateLimitExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc

    return deepxiv_search_payload(candidates)


@app.get("/deepxiv/papers/{arxiv_id}/summary")
async def deepxiv_paper_summary(arxiv_id: str) -> dict:
    """Get paper metadata and TLDR summary from DeepXiv."""
    connector = _get_deepxiv_rest()
    head = await connector.get_paper_metadata(arxiv_id)
    brief = await connector.get_paper_brief(arxiv_id)

    if head is None and brief is None:
        raise HTTPException(
            status_code=404, detail=f"Paper {arxiv_id} not found on DeepXiv"
        )

    return deepxiv_summary_payload(arxiv_id, head, brief)


@app.get("/deepxiv/papers/{arxiv_id}/fulltext")
async def deepxiv_paper_fulltext(arxiv_id: str) -> dict:
    """Get full paper text from DeepXiv."""
    connector = _get_deepxiv_rest()
    text = await connector.get_fulltext(arxiv_id)

    if text is None:
        raise HTTPException(
            status_code=404, detail=f"Full text not available for {arxiv_id}"
        )

    return {"arxiv_id": arxiv_id, "fulltext": text, "length": len(text)}


@app.get("/deepxiv/papers/{arxiv_id}/sections/{section_name}")
async def deepxiv_paper_section(arxiv_id: str, section_name: str) -> dict:
    """Get a specific section from a paper via DeepXiv."""
    connector = _get_deepxiv_rest()
    content = await connector.get_section(arxiv_id, section_name)

    if content is None:
        raise HTTPException(
            status_code=404,
            detail=f"Section '{section_name}' not found for {arxiv_id}",
        )

    return {"arxiv_id": arxiv_id, "section": section_name, "content": content}


@app.post("/deepxiv/agent/filter")
async def deepxiv_agent_filter(
    request: Request,
    query: str = Form(...),
    max_results: int = Form(default=20),
    search_mode: str = Form(default="hybrid"),
) -> dict:
    """Search arXiv via DeepXiv, then filter with GLM agent.

    Returns only the most relevant papers with scores and explanations.
    """
    try:
        async with runtime_limits.budget_manager.enforce(
            runtime_limits.AGENT_FILTER_POLICY,
            _client_budget_key(request),
        ):
            connector = _get_deepxiv_rest()
            agent = _get_deepxiv_agent_rest()

            candidates = await connector.search(
                query,
                max_results=min(max_results, 200),
                search_mode=search_mode,
            )

            papers_for_agent = [
                {
                    "title": c.title,
                    "abstract": c.abstract or "",
                    "arxiv_id": c.arxiv_id,
                    "authors": c.authors,
                    "year": c.year,
                    "citation_count": c.citation_count,
                }
                for c in candidates
            ]

            filtered = await agent.filter_papers(papers_for_agent, query)
    except runtime_limits.RateLimitExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc

    return {
        "query": query,
        "total_searched": len(papers_for_agent),
        "total_selected": len(filtered),
        "papers": filtered,
    }
