"""Core retrieval orchestration for ScholarTrace."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from scholartrace.config import Settings, get_settings
from scholartrace.connectors.arxiv import ArxivConnector
from scholartrace.connectors.base import BaseConnector
from scholartrace.connectors.crossref import CrossrefConnector
from scholartrace.connectors.deepxiv_connector import DeepXivConnector
from scholartrace.connectors.dblp import DblpConnector
from scholartrace.connectors.openalex import OpenAlexConnector
from scholartrace.connectors.openreview import OpenReviewConnector
from scholartrace.connectors.semantic_scholar import SemanticScholarConnector
from scholartrace.deepxiv.agent import DeepXivAgent, DeepXivAgentError
from scholartrace.models.schemas import RawCandidate, Theme, Work
from scholartrace.services.dedup import deduplicate_candidates_async
from scholartrace.services.prompt_budget import DEFAULT_PROMPT_BUDGET, PromptBudget
from scholartrace.services.ranking import rank_papers_async
from scholartrace.services.storage import StorageService
from scholartrace.services.theme_parser import parse_theme
from scholartrace.services.timing import PipelineTimer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Multi-model concurrent pool
# ---------------------------------------------------------------------------
# Each model gets its own semaphore with a configured concurrency limit.
# When a request arrives, we try models in priority order; if the top model's
# semaphore is exhausted (or the model is in cooldown after a recent error),
# we move on to the next one.  This lets different models handle different
# requests *simultaneously*, maximising throughput under load.


@dataclass
class ModelPoolEntry:
    """One model slot in the concurrent pool."""

    backend: str
    model: str
    api_key: str
    base_url: str
    max_concurrent: int
    semaphore: asyncio.Semaphore
    last_error_time: float = 0.0
    error_count: int = 0

    @property
    def in_cooldown(self) -> bool:
        settings = get_settings()
        return (
            time.monotonic() - self.last_error_time
        ) < settings.model_pool_cooldown_seconds

    def record_error(self) -> None:
        self.error_count += 1
        self.last_error_time = time.monotonic()

    def record_success(self) -> None:
        self.error_count = 0


class ModelPool:
    """Priority-ordered pool of LLM models with per-model concurrency control."""

    _instance: ModelPool | None = None
    # Lazy-init: see _get_lock().  Avoids creating an asyncio.Lock at import
    # time, which historically bound itself to whatever event loop was active
    # on older Python versions and could break under multiple event loops.
    _lock: asyncio.Lock | None = None

    def __init__(self, entries: list[ModelPoolEntry]) -> None:
        self._entries = entries

    @classmethod
    def _get_lock(cls) -> asyncio.Lock:
        if cls._lock is None:
            cls._lock = asyncio.Lock()
        return cls._lock

    @classmethod
    async def get(cls, settings: Settings) -> ModelPool:
        """Return (and lazily create) the singleton ModelPool."""
        if cls._instance is None:
            async with cls._get_lock():
                if cls._instance is None:
                    cls._instance = cls._build(settings)
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Drop the singleton (useful in tests).

        Also drops the lazily-created lock so the next ``get()`` rebinds to
        whatever event loop is active at that point.
        """
        cls._instance = None
        cls._lock = None

    # ---- acquisition ---------------------------------------------------

    async def acquire(self, timeout: float = 5.0) -> ModelPoolEntry:
        """Acquire the first available (not in cooldown, semaphore free) model.

        Waits up to *timeout* seconds.  Raises RuntimeError if nothing frees
        up in time.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for entry in self._entries:
                if entry.in_cooldown:
                    continue
                # Non-blocking try-acquire
                try:
                    await asyncio.wait_for(entry.semaphore.acquire(), timeout=0.05)
                    return entry
                except asyncio.TimeoutError:
                    continue
            # Nothing free right now — brief pause before retrying
            await asyncio.sleep(0.05)
        raise RuntimeError("ModelPool: no model available within timeout")

    def release(self, entry: ModelPoolEntry, *, success: bool | None) -> None:
        """Release a model slot back to the pool."""
        if success:
            entry.record_success()
        elif success is False:
            entry.record_error()
        entry.semaphore.release()

    @property
    def entries(self) -> list[ModelPoolEntry]:
        return list(self._entries)

    # ---- build ---------------------------------------------------------

    @staticmethod
    def _build(settings: Settings) -> ModelPool:
        entries: list[ModelPoolEntry] = []
        model_path = settings.model_path

        if model_path == "deepseek_flash":
            # DeepSeek Flash path: single model with 1M context
            entries.append(
                ModelPoolEntry(
                    backend="deepseek",
                    model=settings.deepseek_flash_model,
                    api_key=settings.deepseek_api_key,
                    base_url=settings.deepseek_base_url,
                    max_concurrent=settings.deepseek_flash_max_concurrent,
                    semaphore=asyncio.Semaphore(settings.deepseek_flash_max_concurrent),
                )
            )
        elif model_path == "glm_extended":
            # GLM Extended path: glm-4.6 + glm-4.5 pool
            for model_name in settings.glm_extended_models.split(","):
                model_name = model_name.strip()
                if not model_name:
                    continue
                entries.append(
                    ModelPoolEntry(
                        backend="glm",
                        model=model_name,
                        api_key=settings.bigmodel_api_key,
                        base_url=settings.bigmodel_base_url,
                        max_concurrent=settings.glm_extended_max_concurrent,
                        semaphore=asyncio.Semaphore(
                            settings.glm_extended_max_concurrent
                        ),
                    )
                )
        else:
            # Default path: glm-5-turbo primary + fallbacks + deepseek + qwen
            entries.append(
                ModelPoolEntry(
                    backend="glm",
                    model=settings.bigmodel_model,
                    api_key=settings.bigmodel_api_key,
                    base_url=settings.bigmodel_base_url,
                    max_concurrent=settings.glm_primary_max_concurrent,
                    semaphore=asyncio.Semaphore(settings.glm_primary_max_concurrent),
                )
            )

            for model_name in settings.bigmodel_fallback_models.split(","):
                model_name = model_name.strip()
                if not model_name:
                    continue
                entries.append(
                    ModelPoolEntry(
                        backend="glm",
                        model=model_name,
                        api_key=settings.bigmodel_api_key,
                        base_url=settings.bigmodel_base_url,
                        max_concurrent=settings.glm_fallback_max_concurrent,
                        semaphore=asyncio.Semaphore(
                            settings.glm_fallback_max_concurrent
                        ),
                    )
                )

            if settings.deepseek_api_key.strip():
                entries.append(
                    ModelPoolEntry(
                        backend="deepseek",
                        model=settings.deepseek_model,
                        api_key=settings.deepseek_api_key,
                        base_url=settings.deepseek_base_url,
                        max_concurrent=settings.deepseek_max_concurrent,
                        semaphore=asyncio.Semaphore(settings.deepseek_max_concurrent),
                    )
                )

            if settings.qwen_base_url.strip():
                entries.append(
                    ModelPoolEntry(
                        backend="qwen",
                        model=settings.qwen_model,
                        api_key=settings.qwen_api_key,
                        base_url=settings.qwen_base_url,
                        max_concurrent=settings.qwen_max_concurrent,
                        semaphore=asyncio.Semaphore(settings.qwen_max_concurrent),
                    )
                )

        logger.info(
            "[PIPELINE] ModelPool initialised (path=%s) with %d models: %s",
            model_path,
            len(entries),
            ", ".join(f"{e.model}({e.max_concurrent})" for e in entries),
        )
        return ModelPool(entries)


# Module-level convenience wrapper around ModelPool._get_lock().  Importing
# this name (e.g. in tests) does NOT create the underlying asyncio.Lock —
# the lock is only constructed on first call, which must happen inside an
# event loop.
def _get_lock() -> asyncio.Lock:
    return ModelPool._get_lock()


@dataclass(frozen=True)
class QueryPipelineResult:
    theme: Theme
    total_retrieved: int
    total_after_dedup: int
    total_after_first_stage: int
    total_agent_candidates: int
    total_final: int
    works: list[Work]
    status: str = "success"
    errors: list[str] = field(default_factory=list)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    selection_origin: str = "agent"


class QueryPipelineRuntimeError(RuntimeError):
    """Raised when the MCP query pipeline cannot finish honestly."""


def _has_usable_deepxiv_tokens(settings: Settings) -> bool:
    return any(token.strip() for token in settings.deepxiv_tokens.split(","))


def _candidate_to_work(candidate: RawCandidate) -> Work:
    """Convert a deduplicated RawCandidate into a Work object."""
    return Work(
        doi=candidate.doi,
        arxiv_id=candidate.arxiv_id,
        openalex_id=candidate.openalex_id,
        s2_id=candidate.s2_id,
        dblp_key=candidate.dblp_key,
        openreview_id=candidate.openreview_id,
        title=candidate.title,
        authors=candidate.authors,
        year=candidate.year,
        venue=candidate.venue,
        abstract=candidate.abstract,
        citation_count=candidate.citation_count,
        reference_count=candidate.reference_count,
        source_provenance=candidate.source_provenance,
        pdf_url=candidate.pdf_url,
        html_url=candidate.html_url,
        oa_url=candidate.oa_url,
    )


def _build_connectors(settings: Settings) -> list[BaseConnector]:
    """Instantiate the unified source connectors for retrieval."""
    connectors: list[BaseConnector] = [
        OpenAlexConnector(settings=settings),
        ArxivConnector(settings=settings),
        SemanticScholarConnector(settings=settings),
        DblpConnector(settings=settings),
        OpenReviewConnector(settings=settings),
        CrossrefConnector(settings=settings),
    ]

    deepxiv_configured = _has_usable_deepxiv_tokens(settings) or (
        settings.deepxiv_auto_register
        and bool(settings.deepxiv_register_sdk_secret.strip())
    )
    if deepxiv_configured:
        connectors.append(DeepXivConnector(settings=settings))
    else:
        logger.info(
            "DeepXiv is not configured for unified retrieval; skipping DeepXiv connector"
        )

    return connectors


async def _fan_out_query(
    connectors: list[BaseConnector],
    query: str,
    max_results: int,
    *,
    connector_timeout: float = 45.0,
    diagnostics: list[dict] | None = None,
) -> list[RawCandidate]:
    """Run one query against all connectors concurrently, tolerating individual failures.

    Each connector is wrapped with *connector_timeout* so a slow source cannot
    block the entire retrieval.
    """
    timer = PipelineTimer(f"fan_out_query({query[:50]})")

    async def _safe_search(connector: BaseConnector) -> list[RawCandidate]:
        with timer.stage(f"connector: {connector.source_name}"):
            try:
                return await asyncio.wait_for(
                    connector.search(query, max_results=max_results),
                    timeout=connector_timeout,
                )
            except asyncio.TimeoutError:
                raise RuntimeError(
                    f"{connector.source_name} timed out after {connector_timeout:.0f}s"
                )

    tasks = [_safe_search(c) for c in connectors]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    candidates: list[RawCandidate] = []
    for connector, result in zip(connectors, results):
        if diagnostics is not None:
            diagnostics.append({"stage": "retrieval", "source": str(connector.source_name),
                "query": query, "status": "error" if isinstance(result, Exception) else "success",
                "error_code": type(result).__name__ if isinstance(result, Exception) else None,
                "returned_count": 0 if isinstance(result, Exception) else len(result)})
        if isinstance(result, Exception):
            logger.warning(
                "Connector %s failed for query %r: %s",
                connector.source_name,
                query,
                result,
            )
            continue
        candidates.extend(result)
    timer.log_summary()
    return candidates


async def _collect_ranked_works(
    theme: Theme,
    storage: StorageService,
    settings: Settings,
    diagnostics: list[dict] | None = None,
) -> tuple[list[Work], int, int]:
    max_attempts = 1 + max(0, settings.retrieval_query_max_retries)
    timer = PipelineTimer("collect_ranked_works")

    for attempt in range(max_attempts):
        connectors = _build_connectors(settings)
        try:
            if attempt == 0:
                storage.save_theme(theme)

            all_candidates: list[RawCandidate] = []
            with timer.stage("all_queries_fan_out"):
                query_results = await asyncio.gather(
                    *[
                        _fan_out_query(
                            connectors,
                            query,
                            settings.max_results_per_source_per_query,
                            connector_timeout=settings.retrieval_connector_timeout_seconds,
                            diagnostics=diagnostics,
                        )
                        for query in theme.parsed_queries
                    ],
                    return_exceptions=True,
                )
                for result in query_results:
                    if isinstance(result, Exception):
                        logger.warning("Query fan-out failed: %s", result)
                        continue
                    all_candidates.extend(result)

            if not all_candidates and attempt < max_attempts - 1:
                logger.warning(
                    "[PIPELINE] All connectors returned 0 candidates (attempt %d/%d), retrying",
                    attempt + 1,
                    max_attempts,
                )
                continue

            logger.info(
                "[PIPELINE] Collected %d raw candidates across %d queries",
                len(all_candidates),
                len(theme.parsed_queries),
            )

            deduped = await deduplicate_candidates_async(all_candidates)
            logger.info("[PIPELINE] After dedup: %d candidates", len(deduped))

            with timer.stage("ranking"):
                works = [_candidate_to_work(candidate) for candidate in deduped]
                ranked = await rank_papers_async(works, theme)
            timer.log_summary()
            return ranked, len(all_candidates), len(deduped)
        finally:
            await asyncio.gather(
                *[connector.close() for connector in connectors],
                return_exceptions=True,
            )

    # All retries exhausted — return empty
    logger.warning("[PIPELINE] All retrieval attempts exhausted, returning empty")
    return [], 0, 0


def _estimate_papers_tokens(
    papers: list[dict[str, Any]],
    question: str,
    system_prompt: str,
) -> int:
    """Roughly estimate token cost for a set of papers + system/user messages."""
    budget = DEFAULT_PROMPT_BUDGET
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    fixed_cost = budget.estimate_messages(messages)
    paper_cost = sum(
        budget.estimate_text(DeepXivAgent.paper_snippet(p)) for p in papers
    )
    return fixed_cost + paper_cost


def _get_model_context_tokens(entry: ModelPoolEntry, settings: Settings) -> int:
    """Return the context window size for a given model pool entry.

    Used for PromptBudget batch sizing — this is the total input+output budget.
    """
    if entry.backend == "deepseek" and settings.model_path == "deepseek_flash":
        return 1_000_000
    if entry.backend == "glm":
        if "4.6" in entry.model:
            return 200_000
        if "4.5" in entry.model:
            return 128_000
        return 128_000  # glm-5-turbo and other GLM models
    if entry.backend == "deepseek":
        return 128_000
    if entry.backend == "qwen":
        return 32_768
    return 128_000


def _get_model_max_output_tokens(entry: ModelPoolEntry, settings: Settings) -> int:
    """Return the maximum output tokens (max_tokens) for a given model pool entry.

    This is NOT the same as context window — it's the API's max_tokens limit.
    For GLM models with thinking enabled, max_tokens is capped at 128K even when
    the context window is 200K.
    """
    if entry.backend == "deepseek":
        # deepseek-v4-flash/v4-pro: max output = 384K (393216)
        # deepseek-chat (legacy): max output = 128K
        if "v4" in entry.model:
            return 393_216
        return 128_000
    if entry.backend == "glm":
        # glm-4.5 max output is 96K (98304); glm-4.6 max output is 128K (131072)
        if "4.5" in entry.model:
            return 98_304
        return 131_072
    if entry.backend == "qwen":
        return 32_768
    return 128_000


async def _batched_select_papers(
    agent: DeepXivAgent,
    paper_dicts: list[dict[str, Any]],
    theme_description: str,
    system_prompt: str,
    context_tokens: int,
    requested_final: int,
    timer: PipelineTimer,
    diagnostics: list[dict] | None = None,
) -> list[dict[str, Any]]:
    """Select papers using batched LLM calls if papers exceed context window.

    For models with large context (e.g. deepseek_flash 1M), fits everything
    in a single call.  For smaller context windows, splits papers into
    batches, calls select_papers() per batch, then merges results.
    """
    budget = PromptBudget(model_context_tokens=context_tokens)

    # Estimate each paper's snippet cost
    snippets = [DeepXivAgent.paper_snippet(p, budget) for p in paper_dicts]
    fixed_messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Research Question: {theme_description}\n\nPapers:\n",
        },
    ]
    batches = budget.pack_items(
        snippets,
        fixed_messages=fixed_messages,
        prefix=f"Research Question: {theme_description}\n\nPapers:\n",
        separator="\n",
    )

    if len(batches) <= 1:
        # Single batch — direct call, no index adjustment needed
        with timer.stage("select_papers(single_batch)"):
            return await agent.select_papers(
                paper_dicts,
                theme_description,
                max_select=requested_final,
                system_prompt=system_prompt,
            )

    # Multiple batches — call per batch, adjust indices, merge
    logger.info(
        "[PIPELINE] Batching %d papers into %d calls (context=%dK)",
        len(paper_dicts),
        len(batches),
        context_tokens // 1000,
    )
    merged: dict[int, dict[str, Any]] = {}  # original_index -> result
    offset = 0  # running index into original paper_dicts
    dropped_batches = 0

    for batch_idx, batch in enumerate(batches):
        batch_size = len(batch)
        batch_papers = paper_dicts[offset : offset + batch_size]
        offset += batch_size

        if not batch_papers:
            continue

        per_batch_select = requested_final
        with timer.stage(f"select_papers(batch_{batch_idx + 1}/{len(batches)})"):
            try:
                batch_results = await agent.select_papers(
                    batch_papers,
                    theme_description,
                    max_select=per_batch_select,
                    system_prompt=system_prompt,
                )
            except (DeepXivAgentError, Exception):
                # Retry once
                try:
                    batch_results = await agent.select_papers(
                        batch_papers,
                        theme_description,
                        max_select=per_batch_select,
                        system_prompt=system_prompt,
                    )
                except (DeepXivAgentError, Exception) as retry_exc:
                    logger.error(
                        "[PIPELINE] Batch %d/%d DROPPED (retry also failed): %s",
                        batch_idx + 1,
                        len(batches),
                        retry_exc,
                    )
                    if diagnostics is not None:
                        diagnostics.append({"stage": "selection", "batch": batch_idx + 1,
                            "status": "error", "error_code": type(retry_exc).__name__,
                            "candidate_count": batch_size})
                    dropped_batches += 1
                    continue

        # Adjust indices back to original paper_dicts
        batch_offset = offset - batch_size
        for item in batch_results:
            batch_local_idx = item.get("index")
            if (
                not isinstance(batch_local_idx, int)
                or batch_local_idx >= batch_size
                or batch_local_idx < 0
            ):
                continue
            orig_idx = batch_offset + batch_local_idx
            item["index"] = orig_idx
            # Keep highest relevance if same paper appears in multiple batches
            if orig_idx in merged:
                old_rel = float(merged[orig_idx].get("relevance", 0) or 0)
                new_rel = float(item.get("relevance", 0) or 0)
                if new_rel > old_rel:
                    merged[orig_idx] = item
            else:
                merged[orig_idx] = item

    if dropped_batches:
        logger.warning(
            "[PIPELINE] Batched selection dropped %d/%d batches",
            dropped_batches,
            len(batches),
        )

    # Local ranks cannot be compared across independently assessed batches.
    # Compare the common relevance scale and assign one global selected rank.
    globally_ordered = sorted(merged.values(), key=lambda item: (-item["relevance"], item["index"]))
    rank = 0
    for item in globally_ordered:
        if item["selected"]:
            rank += 1
            item["final_rank"] = rank
        else:
            item["final_rank"] = None
    return globally_ordered


def _collect_selection_works(
    results: list[dict[str, Any]],
    agent_candidates: list[Work],
) -> tuple[list[Work], list[Work]]:
    """Convert select_papers() results into (all_scored, selected) works."""
    from scholartrace.models.selection import validate_selection
    results = validate_selection(results, len(agent_candidates))
    scored: list[Work] = []
    selected: list[Work] = []
    for item in results:
        idx = item.get("index")
        if not isinstance(idx, int) or not (0 <= idx < len(agent_candidates)):
            continue
        # Map select_papers() output fields to the annotation format
        relevance = float(item.get("relevance", 0) or 0)
        final_rank = item.get("final_rank")
        annotated_item = {
            "agent_score": relevance + (10 - (20 if final_rank is None else final_rank)) * 0.5,
            "agent_rank": final_rank,
            "agent_rationale": item.get("reason", ""),
        }
        work = _annotated_work(agent_candidates[idx], annotated_item)
        scored.append(work)
        if item.get("selected"):
            selected.append(work)
    return scored, selected


def _annotated_work(work: Work, rerank: dict[str, Any]) -> Work:
    annotated = work.model_copy(deep=True)
    annotated.agent_score = float(rerank.get("agent_score", 0.0) or 0.0)
    annotated.agent_rank = rerank.get("agent_rank")
    annotated.agent_rationale = rerank.get("agent_rationale")
    return annotated


async def run_retrieval(
    theme: Theme,
    storage: StorageService,
    settings: Settings | None = None,
) -> list[Work]:
    """Execute the broad retrieval pipeline used by the REST layer."""
    resolved = settings or get_settings()

    try:
        ranked, _, _ = await _collect_ranked_works(theme, storage, resolved)
        works = storage.replace_theme_results(theme.id, ranked)
        logger.info(
            "Retrieval complete: %d works saved for theme %s", len(works), theme.id
        )
        return works
    except Exception:
        logger.exception("Retrieval failed for theme %s", theme.id)
        raise


async def run_query_pipeline(
    document_text: str,
    storage: StorageService,
    settings: Settings | None = None,
    *,
    final_limit: int | None = None,
    agent_candidate_limit: int | None = None,
    coarse_pool_limit: int | None = None,
    include_rationale: bool = True,
) -> QueryPipelineResult:
    """Execute the MCP query pipeline with built-in DeepXiv agent reranking.

    This function NEVER raises exceptions. All errors are caught and converted
    to fallback results so the MCP client always receives papers.
    """
    del include_rationale  # payload shaping decides whether rationale is exposed.

    resolved = settings or get_settings()

    pipeline_start = time.monotonic()
    pipeline_timer = PipelineTimer("query_pipeline")
    pipeline_status = "success"
    pipeline_errors: list[str] = []
    diagnostics: list[dict] = []
    selection_origin = "agent"
    logger.info(
        "[PIPELINE] === Query pipeline started === "
        "final_limit=%s agent_candidate_limit=%s coarse_pool_limit=%s",
        final_limit,
        agent_candidate_limit,
        coarse_pool_limit,
    )

    with pipeline_timer.stage("parse_theme"):
        # parse_theme may make a sync HTTP LLM call (up to 30s) internally;
        # run it in a thread so it does not block the event loop.
        try:
            theme = await asyncio.to_thread(parse_theme, document_text)
        except Exception as exc:
            logger.exception("[PIPELINE] Theme parsing failed; using raw text")
            theme = Theme(
                id="parse-failed",
                document_text=document_text,
                parsed_queries=[document_text[:200]] if document_text else [],
            )
            pipeline_status = "fallback"
            pipeline_errors.append(f"parse_theme: {exc}")
    logger.info(
        "[PIPELINE] Theme parsed in %.2fs: id=%s queries=%d",
        time.monotonic() - pipeline_start,
        theme.id,
        len(theme.parsed_queries),
    )

    # --- Stage 1: Retrieval ---
    with pipeline_timer.stage("retrieval"):
        try:
            async with asyncio.timeout(resolved.retrieval_total_timeout_seconds):
                (
                    ranked,
                    total_retrieved,
                    total_after_dedup,
                ) = await _collect_ranked_works(
                    theme,
                    storage,
                    resolved,
                    diagnostics=diagnostics,
                )
            logger.info(
                "[PIPELINE] Retrieval done: raw=%d dedup=%d ranked=%d",
                total_retrieved,
                total_after_dedup,
                len(ranked),
            )
        except Exception as retrieval_exc:
            logger.exception(
                "[PIPELINE] Retrieval FAILED for theme %s",
                theme.id,
            )
            saved = storage.replace_theme_results(theme.id, [])
            return QueryPipelineResult(
                theme=theme,
                total_retrieved=0,
                total_after_dedup=0,
                total_after_first_stage=0,
                total_agent_candidates=0,
                total_final=0,
                works=saved,
                status="retrieval_failed",
                errors=[type(retrieval_exc).__name__],
                diagnostics=diagnostics,
            )

    retrieval_failures = [d for d in diagnostics if d.get("status") == "error"]
    if retrieval_failures:
        pipeline_status = "partial" if ranked else "retrieval_failed"
        pipeline_errors.append("Some retrieval sources failed; coverage is incomplete.")
    total_after_first_stage = len(ranked)
    coarse_limit = (
        resolved.target_candidate_pool if coarse_pool_limit is None else coarse_pool_limit
    )
    coarse_pool = ranked[: max(1, coarse_limit)] if ranked else []
    candidate_limit = (
        resolved.agent_candidate_limit
        if agent_candidate_limit is None
        else agent_candidate_limit
    )
    agent_candidates = coarse_pool[: max(1, candidate_limit)] if coarse_pool else []
    requested_final = resolved.final_limit if final_limit is None else final_limit

    if not agent_candidates:
        saved = storage.replace_theme_results(theme.id, [])
        return QueryPipelineResult(
            theme=theme,
            total_retrieved=total_retrieved,
            total_after_dedup=total_after_dedup,
            total_after_first_stage=total_after_first_stage,
            total_agent_candidates=0,
            total_final=0,
            works=saved, status=pipeline_status, errors=pipeline_errors, diagnostics=diagnostics,
        )

    # Use compressed summary for Agent if available, otherwise full document text
    theme_description = (
        theme.compressed_summary if theme.compressed_summary else theme.document_text
    )

    # Build paper dicts for the agent
    paper_dicts = [
        {
            "title": work.title,
            "abstract": work.abstract or "",
            "authors": work.authors,
            "year": work.year,
            "venue": work.venue,
            "citation_count": work.citation_count,
        }
        for work in agent_candidates
    ]

    # --- Agent refinement: batched select_papers() via ModelPool ---
    pool = await ModelPool.get(resolved)
    system_prompt = DeepXivAgent.build_stage2_prompt(max_select=requested_final)

    logger.info(
        "[PIPELINE] Agent refinement: %d papers, pool=%s",
        len(paper_dicts),
        ", ".join(f"{e.model}({e.max_concurrent})" for e in pool.entries),
    )

    selection_results: list[dict[str, Any]] | None = None
    max_attempts = len(pool.entries) * 2  # try each model up to twice
    last_error = ""

    try:
        with pipeline_timer.stage("agent_refinement"):
            async with asyncio.timeout(resolved.agent_total_timeout_seconds):
                for attempt in range(max_attempts):
                    try:
                        entry = await pool.acquire(timeout=5.0)
                    except RuntimeError:
                        logger.warning(
                            "[PIPELINE] ModelPool exhausted, using deterministic fallback"
                        )
                        break

                    logger.info(
                        "[PIPELINE] Attempt %d/%d: acquired %s/%s (cooldown=%s)",
                        attempt + 1,
                        max_attempts,
                        entry.backend,
                        entry.model,
                        entry.in_cooldown,
                    )

                    context_tokens = _get_model_context_tokens(entry, resolved)
                    max_output_tokens = _get_model_max_output_tokens(entry, resolved)
                    agent = DeepXivAgent(
                        api_key=entry.api_key,
                        base_url=entry.base_url,
                        model=entry.model,
                        backend=entry.backend,
                        request_timeout_seconds=resolved.deepxiv_agent_http_timeout_seconds,
                        total_timeout_seconds=resolved.agent_total_timeout_seconds,
                        max_retries=0,
                        retry_backoff_seconds=resolved.deepxiv_agent_retry_backoff_seconds,
                        context_tokens=context_tokens,
                        max_output_tokens=max_output_tokens,
                    )
                    succeeded = None
                    try:
                        selection_results = await _batched_select_papers(
                            agent,
                            paper_dicts,
                            theme_description,
                            system_prompt=system_prompt,
                            context_tokens=context_tokens,
                            requested_final=requested_final,
                            timer=pipeline_timer,
                            diagnostics=diagnostics,
                        )
                        succeeded = True
                        logger.info(
                            "[PIPELINE] %s/%s SUCCEEDED, selected=%d",
                            entry.backend,
                            entry.model,
                            len(selection_results) if selection_results else 0,
                        )
                        break
                    except (DeepXivAgentError, Exception) as exc:
                        last_error = str(exc)
                        succeeded = False
                        logger.warning(
                            "[PIPELINE] %s/%s FAILED: %s",
                            entry.backend,
                            entry.model,
                            exc,
                        )
                    finally:
                        pool.release(entry, success=succeeded)
                        await agent.close()
    except TimeoutError:
        logger.warning(
            "[PIPELINE] Agent refinement timed out after %ds",
            resolved.agent_total_timeout_seconds,
        )
        pipeline_status = "timeout"

    # Deterministic fallback if all model attempts failed
    if selection_results is None:
        selection_origin = "deterministic_fallback"
        logger.warning(
            "[PIPELINE] ALL models FAILED; deterministic fallback. Last error: %s",
            last_error,
        )
        if pipeline_status == "success":
            pipeline_status = "fallback"
        if last_error:
            pipeline_errors.append(last_error)
        fallback_agent = DeepXivAgent(
            api_key="",
            base_url=resolved.bigmodel_base_url,
            model="fallback",
            fallback_top_k=resolved.deepxiv_agent_fallback_top_k,
        )
        try:
            fallback_rerank = await fallback_agent.rerank_papers(
                paper_dicts,
                theme_description,
            )
        finally:
            await fallback_agent.close()
        # rerank_papers() returns {index, selected, agent_score, agent_rank,
        # agent_rationale}; the pipeline consumes select_papers()-shaped dicts.
        selection_results = [
            {
                "index": item["index"],
                "selected": bool(item.get("selected")),
                "final_rank": rank,
                "relevance": float(item.get("agent_score", 0) or 0),
                "reason": item.get("agent_rationale", ""),
            }
            for rank, item in enumerate(fallback_rerank, start=1)
            if isinstance(item.get("index"), int)
        ]

    if not selection_results:
        saved = storage.replace_theme_results(theme.id, [])
        return QueryPipelineResult(
            theme=theme,
            total_retrieved=total_retrieved,
            total_after_dedup=total_after_dedup,
            total_after_first_stage=total_after_first_stage,
            total_agent_candidates=len(agent_candidates),
            total_final=0,
            works=saved,
            status=pipeline_status,
            errors=pipeline_errors, diagnostics=diagnostics, selection_origin=selection_origin,
        )

    if any(d.get("stage") == "selection" and d.get("status") == "error" for d in diagnostics):
        pipeline_status = "partial"
        pipeline_errors.append("Some selection batches failed; candidate coverage is incomplete.")
    scored, selected = _collect_selection_works(selection_results, agent_candidates)
    # Ensure fallback/supplement picks are truly top-scored, not LLM output order.
    scored.sort(key=lambda w: w.agent_score, reverse=True)

    # final_limit is a ceiling. Explicit scientific rejection is never
    # overridden to fill a list, and array order is not a ranking signal.
    selected.sort(key=lambda work: (work.agent_rank or float("inf"), -work.agent_score, work.id))

    final_works = selected[: max(1, requested_final)]
    with pipeline_timer.stage("storage_save"):
        saved = storage.replace_theme_results(theme.id, final_works)
    pipeline_timer.log_summary()
    logger.info(
        "[PIPELINE] === DONE in %.2fs total === theme=%s final=%d papers",
        time.monotonic() - pipeline_start,
        theme.id,
        len(saved),
    )
    return QueryPipelineResult(
        theme=theme,
        total_retrieved=total_retrieved,
        total_after_dedup=total_after_dedup,
        total_after_first_stage=total_after_first_stage,
        total_agent_candidates=len(agent_candidates),
        total_final=len(saved),
        works=saved,
        status=pipeline_status,
        errors=pipeline_errors, diagnostics=diagnostics, selection_origin=selection_origin,
    )


async def run_retrieval_for_document(
    document_text: str,
    storage: StorageService,
    settings: Settings | None = None,
) -> tuple[Theme, list[Work]]:
    """Convenience: parse a document into a Theme, then run the broad retrieval pipeline."""
    theme = await asyncio.to_thread(parse_theme, document_text)
    storage.save_theme(theme)

    works = await run_retrieval(theme, storage, settings=settings)
    return theme, works
