"""Tests for the FastAPI REST API."""

from __future__ import annotations

import os
import tempfile
import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from scholartrace.api.rest import app
from scholartrace.models.schemas import AccessStatus, Artifact, ArtifactKind, Work, Theme
from scholartrace.services import runtime_limits
from scholartrace.services.storage import StorageService


@pytest.fixture(autouse=True)
def _reset_module_singletons():
    """Reset module-level singletons so each test gets a fresh storage."""
    import scholartrace.api.rest as rest_module
    rest_module._storage = None
    rest_module._settings = None
    yield
    rest_module._storage = None
    rest_module._settings = None


@pytest.fixture(autouse=True)
def _reset_runtime_budgets():
    asyncio.run(runtime_limits.budget_manager.reset())
    yield
    asyncio.run(runtime_limits.budget_manager.reset())


@pytest.fixture(autouse=True)
def _offline_settings(monkeypatch: pytest.MonkeyPatch):
    """Keep tests offline: no .env API keys, no REST auth."""
    monkeypatch.setenv("SCHOLARTRACE_BIGMODEL_API_KEY", "")
    monkeypatch.setenv("SCHOLARTRACE_DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("SCHOLARTRACE_ACCESS_TOKEN", "")


@pytest.fixture
def client():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        # Monkey-patch the settings to point at our temp database.
        import scholartrace.api.rest as rest_module
        from scholartrace.config import Settings

        test_settings = Settings(
            data_dir=os.path.join(tmpdir, "data"),
            db_path=db_path,
            access_token="",
        )
        test_settings.data_dir.mkdir(parents=True, exist_ok=True)

        storage = StorageService(db_path)
        storage.init_db()

        rest_module._storage = storage
        rest_module._settings = test_settings

        yield TestClient(app)

        storage.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_theme(storage: StorageService, text: str = "RLHF and reward hacking") -> Theme:
    from scholartrace.services.theme_parser import parse_theme
    theme = parse_theme(text)
    storage.save_theme(theme)
    return theme


def _make_work(storage: StorageService, title: str = "Test Paper", theme_id: str | None = None) -> Work:
    work = Work(title=title, authors=["Alice", "Bob"], year=2024, venue="ICML",
                abstract="A test abstract.", composite_score=0.85)
    storage.save_work(work)
    if theme_id:
        storage.link_theme_work(theme_id, work.id, 1)
    return work


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_health_check(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["version"] == "0.1.0"


def test_create_theme(client: TestClient):
    resp = client.post(
        "/themes", data={"text": "Reinforcement learning from human feedback and reward hacking in large language models"})
    assert resp.status_code == 200
    data = resp.json()
    assert "id" in data
    assert isinstance(data["parsed_queries"], list)
    assert len(data["parsed_queries"]) > 0


def test_list_papers_empty(client: TestClient):
    import scholartrace.api.rest as rest_module
    theme = _make_theme(rest_module._storage)
    resp = client.get(f"/themes/{theme.id}/papers")
    assert resp.status_code == 200
    assert resp.json() == []


def test_get_paper_not_found(client: TestClient):
    resp = client.get("/papers/nonexistent-id")
    assert resp.status_code == 404


def test_paper_surfaces_redact_internal_metadata(client: TestClient):
    import scholartrace.api.rest as rest_module

    theme = _make_theme(rest_module._storage, text="redaction theme")
    work = Work(
        title="Redacted Paper",
        authors=["Alice", "Bob"],
        year=2024,
        venue="ICLR",
        abstract="A test abstract.",
        source_provenance=["openalex", "arxiv"],
        pdf_url="https://example.com/paper.pdf",
        html_url="https://example.com/paper.html",
        oa_url="https://example.com/oa.pdf",
        citation_count=11,
    )
    rest_module._storage.save_work(work)
    rest_module._storage.link_theme_work(theme.id, work.id, 1)

    paper_resp = client.get(f"/papers/{work.id}")
    assert paper_resp.status_code == 200
    paper = paper_resp.json()
    assert paper["title"] == "Redacted Paper"
    assert "source_provenance" not in paper
    assert "pdf_url" not in paper
    assert "html_url" not in paper
    assert "oa_url" not in paper

    themed_resp = client.get(f"/themes/{theme.id}/papers")
    assert themed_resp.status_code == 200
    themed = themed_resp.json()[0]
    assert themed["title"] == "Redacted Paper"
    assert "source_provenance" not in themed
    assert "pdf_url" not in themed
    assert "html_url" not in themed
    assert "oa_url" not in themed

    export_resp = client.get(f"/themes/{theme.id}/export?format=json")
    assert export_resp.status_code == 200
    exported = export_resp.json()["papers"][0]
    assert exported["title"] == "Redacted Paper"
    assert "source_provenance" not in exported
    assert "pdf_url" not in exported
    assert "html_url" not in exported
    assert "oa_url" not in exported


def test_create_retrieval_job(client: TestClient):
    import scholartrace.api.rest as rest_module
    theme = _make_theme(rest_module._storage)
    with patch(
        "scholartrace.services.retrieval.run_retrieval",
        new=AsyncMock(return_value=[]),
    ):
        resp = client.post("/retrieval/jobs", data={"theme_id": theme.id})
    assert resp.status_code == 200
    data = resp.json()
    assert data["theme_id"] == theme.id
    assert data["status"] == "pending"


def test_get_job_status(client: TestClient):
    import scholartrace.api.rest as rest_module
    theme = _make_theme(rest_module._storage)
    # Create a job first
    with patch(
        "scholartrace.services.retrieval.run_retrieval",
        new=AsyncMock(return_value=[]),
    ):
        create_resp = client.post("/retrieval/jobs", data={"theme_id": theme.id})
    job_id = create_resp.json()["id"]

    resp = client.get(f"/retrieval/jobs/{job_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == job_id
    assert data["theme_id"] == theme.id


def test_export_json(client: TestClient):
    import scholartrace.api.rest as rest_module
    theme = _make_theme(rest_module._storage)
    _make_work(rest_module._storage, title="Export Paper 1", theme_id=theme.id)

    resp = client.get(f"/themes/{theme.id}/export?format=json")
    assert resp.status_code == 200
    data = resp.json()
    assert "theme" in data
    assert "papers" in data
    assert len(data["papers"]) == 1
    assert data["papers"][0]["title"] == "Export Paper 1"


def test_export_markdown(client: TestClient):
    import scholartrace.api.rest as rest_module
    theme = _make_theme(rest_module._storage)
    _make_work(rest_module._storage, title="Markdown Paper", theme_id=theme.id)

    resp = client.get(f"/themes/{theme.id}/export?format=markdown")
    assert resp.status_code == 200
    assert "text/" in resp.headers["content-type"]
    text = resp.text
    assert "ScholarTrace Report" in text
    assert "Markdown Paper" in text
    assert "Alice" in text


def test_theme_not_found(client: TestClient):
    resp = client.get("/themes/nonexistent-id/papers")
    assert resp.status_code == 404


def test_protected_route_requires_bearer_token_when_configured(client: TestClient):
    import scholartrace.api.rest as rest_module

    rest_module._settings.access_token = "phase1-secret"

    unauth = client.get("/papers/nonexistent-id")
    assert unauth.status_code == 401
    assert unauth.json() == {
        "error": {
            "code": "unauthorized",
            "message": "Authentication required",
            "retryable": False,
        }
    }

    health = client.get("/health")
    assert health.status_code == 200

    authed = client.get(
        "/papers/nonexistent-id",
        headers={"Authorization": "Bearer phase1-secret"},
    )
    assert authed.status_code == 404
    assert authed.json() == {
        "error": {
            "code": "not_found",
            "message": "Paper not found",
            "retryable": False,
        }
    }


def test_fulltext_response_redacts_local_path(client: TestClient):
    import scholartrace.api.rest as rest_module

    theme = _make_theme(rest_module._storage)
    work = _make_work(rest_module._storage, title="Redacted Paper", theme_id=theme.id)
    artifact = Artifact(
        work_id=work.id,
        kind=ArtifactKind.PDF,
        source_url="https://example.com/paper.pdf",
        local_path="/tmp/should-not-leak.pdf",
        access_status=AccessStatus.AVAILABLE,
    )
    rest_module._storage.save_artifact(artifact)

    resp = client.get(f"/papers/{work.id}/fulltext")
    assert resp.status_code == 200
    data = resp.json()
    assert data["artifacts"][0]["source_url"] == "https://example.com/paper.pdf"
    assert "local_path" not in data["artifacts"][0]


def test_deepxiv_rest_summary_and_search_contract_are_public_and_thin(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import scholartrace.api.rest as rest_module

    search_calls: list[dict[str, object]] = []

    class _FakeConnector:
        async def search(self, *args, **kwargs):
            search_calls.append(dict(kwargs))
            from types import SimpleNamespace

            return [
                SimpleNamespace(
                    title="DeepXiv Search Paper",
                    authors=["Alice", "Bob"],
                    year=2024,
                    abstract="A long abstract for DeepXiv search payload parity.",
                    arxiv_id="2401.00001",
                    doi="10.1234/deepxiv",
                    citation_count=7,
                )
            ]

        async def get_paper_metadata(self, arxiv_id):
            return {"title": "DeepXiv Head", "arxiv_id": arxiv_id, "pdf_url": "https://leak.example/paper.pdf"}

        async def get_paper_brief(self, arxiv_id):
            return {"tldr": "Brief summary"}

    rest_module._deepxiv_connector_rest = None
    monkeypatch.setattr("scholartrace.connectors.deepxiv_connector.DeepXivConnector", lambda settings=None: _FakeConnector())

    search_resp = client.post(
        "/deepxiv/search",
        data={"query": "parity", "max_results": 5, "authors": "Alice Smith"},
    )
    assert search_resp.status_code == 200
    search_payload = search_resp.json()
    assert search_payload == {
        "total": 1,
        "papers": [
            {
                "title": "DeepXiv Search Paper",
                "authors": ["Alice", "Bob"],
                "year": 2024,
                "abstract": "A long abstract for DeepXiv search payload parity.",
                "arxiv_id": "2401.00001",
                "doi": "10.1234/deepxiv",
                "citation_count": 7,
            }
        ],
    }
    assert search_calls[0]["authors"] == ["Alice Smith"]

    summary_resp = client.get("/deepxiv/papers/2401.00001/summary")
    assert summary_resp.status_code == 200
    summary_payload = summary_resp.json()
    assert summary_payload["arxiv_id"] == "2401.00001"
    assert "metadata" in summary_payload
    assert "brief" in summary_payload
    assert "head" not in summary_payload
    assert "pdf_url" not in summary_payload["metadata"]


def test_fulltext_get_is_cache_only_and_reports_missing_state(client: TestClient):
    import scholartrace.api.rest as rest_module

    work = Work(title="Cache Only REST", pdf_url="https://example.com/paper.pdf")
    rest_module._storage.save_work(work)

    resp = client.get(f"/papers/{work.id}/fulltext")
    assert resp.status_code == 200
    data = resp.json()
    assert data["fulltext_available"] is False
    assert data["acquisition_state"] == "missing"
    assert data["needs_acquisition"] is True


def test_fulltext_acquire_endpoint_uses_explicit_service_call(client: TestClient):
    import scholartrace.api.rest as rest_module

    work = Work(title="Acquire REST", pdf_url="https://example.com/paper.pdf")
    rest_module._storage.save_work(work)

    async def _fake_acquire(target_work, storage, settings):
        target_work.fulltext_available = True
        target_work.access_status = AccessStatus.AVAILABLE
        storage.save_work(target_work)
        return target_work

    with patch("scholartrace.services.fulltext.acquire_fulltext", new=_fake_acquire):
        resp = client.post(f"/papers/{work.id}/fulltext/acquire")

    assert resp.status_code == 200
    data = resp.json()
    assert data["fulltext_available"] is True
    assert data["acquisition_state"] == "available"
    assert data["needs_acquisition"] is False


def test_fulltext_acquire_rate_limit_returns_safe_429(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import scholartrace.api.rest as rest_module

    work_one = Work(title="One", pdf_url="https://example.com/one.pdf")
    work_two = Work(title="Two", pdf_url="https://example.com/two.pdf")
    rest_module._storage.save_work(work_one)
    rest_module._storage.save_work(work_two)

    monkeypatch.setattr(
        runtime_limits,
        "FULLTEXT_ACQUIRE_POLICY",
        runtime_limits.BudgetPolicy("fulltext_acquire", limit=1, window_seconds=60, concurrency=4),
    )

    async def _fake_acquire(target_work, storage, settings):
        return target_work

    with patch("scholartrace.services.fulltext.acquire_fulltext", new=_fake_acquire):
        first = client.post(f"/papers/{work_one.id}/fulltext/acquire")
        second = client.post(f"/papers/{work_two.id}/fulltext/acquire")

    assert first.status_code == 200
    assert second.status_code == 429
    payload = second.json()
    assert payload["error"]["code"] == "rate_limited"
    assert "fulltext_acquire rate limit exceeded" in payload["error"]["message"]
    assert payload["error"]["retryable"] is True


def test_retrieval_job_rate_limit_returns_safe_429(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import scholartrace.api.rest as rest_module

    theme_one = _make_theme(rest_module._storage, text="theme one")
    theme_two = _make_theme(rest_module._storage, text="theme two")

    monkeypatch.setattr(
        runtime_limits,
        "RETRIEVAL_JOB_POLICY",
        runtime_limits.BudgetPolicy("retrieval_job", limit=1, window_seconds=60, concurrency=2),
    )

    with patch(
        "scholartrace.services.retrieval.run_retrieval",
        new=AsyncMock(return_value=[]),
    ):
        first = client.post("/retrieval/jobs", data={"theme_id": theme_one.id})
        second = client.post("/retrieval/jobs", data={"theme_id": theme_two.id})

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["error"]["code"] == "rate_limited"
