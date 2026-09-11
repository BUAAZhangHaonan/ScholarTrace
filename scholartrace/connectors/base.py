from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

from scholartrace.models.schemas import RawCandidate

logger = logging.getLogger(__name__)

_DEFAULT_MAX_RETRIES = 2
_DEFAULT_BASE_BACKOFF = 1.0
# Hard cap on total time spent sleeping across the whole retry chain.
_MAX_RETRY_TOTAL_SECONDS = 60.0


def _retry_after_seconds(resp: httpx.Response) -> float | None:
    """Parse a Retry-After header (delta-seconds or HTTP-date) into seconds."""
    value = resp.headers.get("retry-after")
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        target = parsedate_to_datetime(value)
        return max(0.0, (target - datetime.now(tz=timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return None


class SourceError(RuntimeError):
    """Compact source failure classification without response bodies or credentials."""
    def __init__(self, code: str, message: str, *, retryable: bool = False, http_status: int | None = None):
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.http_status = http_status


def response_json(response: httpx.Response):
    content_type = response.headers.get("content-type", "").lower()
    if "text/html" in content_type:
        sample = response.text[:4096].lower()
        challenge = any(marker in sample for marker in ("making sure you're not a bot", "making sure you&#39;re not a bot", "anubis", "challenge"))
        raise SourceError("upstream_bot_challenge" if challenge else "unexpected_content_type",
            "Upstream returned an HTML bot challenge" if challenge else "Expected JSON but upstream returned HTML",
            http_status=response.status_code)
    try:
        return response.json()
    except ValueError as exc:
        raise SourceError("invalid_json", "Upstream returned invalid JSON", http_status=response.status_code) from exc


class BaseConnector(ABC):
    """Abstract base class for all source connectors."""

    source_name: str = ""

    @abstractmethod
    async def search(self, query: str, max_results: int = 200) -> list[RawCandidate]:
        """Search for papers matching *query*, returning up to *max_results* candidates."""
        ...

    async def get_fulltext_url(self, paper_id: str) -> str | None:
        """Return a direct URL to the full text of *paper_id*, if available."""
        return None

    async def close(self) -> None:
        """Clean up resources (HTTP clients, etc.)."""
        pass

    async def _http_get_with_retry(
        self,
        client: httpx.AsyncClient,
        path: str,
        *,
        params: dict | None = None,
        headers: dict | None = None,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        base_backoff: float = _DEFAULT_BASE_BACKOFF,
    ) -> httpx.Response:
        """Make an HTTP GET with automatic retry on transient errors.

        Retries on: 429 (rate limit), 5xx (server error), httpx.TimeoutException.
        Uses exponential backoff, honoring Retry-After when present
        (waiting max(retry_after, exponential backoff)). The total sleep time
        across the whole chain is capped at _MAX_RETRY_TOTAL_SECONDS; past the
        cap the last error is raised instead of sleeping further.
        """
        started_at = time.monotonic()

        def _over_budget(backoff: float) -> bool:
            return (time.monotonic() - started_at) + backoff > _MAX_RETRY_TOTAL_SECONDS

        for attempt in range(max_retries + 1):
            try:
                resp = await client.get(path, params=params, headers=headers)
                if resp.status_code == 429 and attempt < max_retries:
                    backoff = base_backoff * (2**attempt)
                    retry_after = _retry_after_seconds(resp)
                    if retry_after is not None:
                        backoff = max(backoff, retry_after)
                    logger.warning(
                        "%s rate limited (429), retrying in %.1fs (attempt %d/%d)",
                        self.source_name,
                        backoff,
                        attempt + 1,
                        max_retries + 1,
                    )
                    if _over_budget(backoff):
                        resp.raise_for_status()
                    await asyncio.sleep(backoff)
                    continue
                resp.raise_for_status()
                return resp
            except httpx.HTTPStatusError as exc:
                if (
                    exc.response.status_code in {500, 502, 503, 504}
                    and attempt < max_retries
                ):
                    backoff = base_backoff * (2**attempt)
                    logger.warning(
                        "%s server error (%d), retrying in %.1fs (attempt %d/%d)",
                        self.source_name,
                        exc.response.status_code,
                        backoff,
                        attempt + 1,
                        max_retries + 1,
                    )
                    if _over_budget(backoff):
                        raise
                    await asyncio.sleep(backoff)
                    continue
                raise
            except httpx.TimeoutException:
                if attempt < max_retries:
                    backoff = base_backoff * (2**attempt)
                    logger.warning(
                        "%s timeout, retrying in %.1fs (attempt %d/%d)",
                        self.source_name,
                        backoff,
                        attempt + 1,
                        max_retries + 1,
                    )
                    if _over_budget(backoff):
                        raise
                    await asyncio.sleep(backoff)
                    continue
                raise
        # Should not reach here, but just in case
        raise RuntimeError(f"{self.source_name}: all retries exhausted")
