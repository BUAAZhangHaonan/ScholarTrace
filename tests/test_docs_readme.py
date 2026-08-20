from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def _readme_text(name: str) -> str:
    return (REPO_ROOT / name).read_text(encoding="utf-8")


def test_readmes_document_mcp_workflow_and_auth():
    shared_required_terms = [
        "SSE",
        "stdio",
        "glm-5-turbo",
        "SCHOLARTRACE_ACCESS_TOKEN=g203-mcp",
        '"Authorization": "Bearer g203-mcp"',
        "run_scholartrace_mcp_sse",
        "status_scholartrace_mcp_sse",
        "stop_scholartrace_mcp_sse",
        "agent_candidate_limit",
        "final_limit",
        "SCHOLARTRACE_BIGMODEL_API_KEY",
        ".env",
        "ChatBox",
    ]
    language_specific_terms = {
        "README.md": ["two MCP tools"],
        "README_CN.md": ["两个 MCP 工具"],
    }

    for readme_name in ("README.md", "README_CN.md"):
        text = _readme_text(readme_name)
        for term in shared_required_terms:
            assert term in text, f"{readme_name} is missing {term}"
        for term in language_specific_terms[readme_name]:
            assert term in text, f"{readme_name} is missing {term}"


def test_readmes_align_on_core_runtime_story():
    english = _readme_text("README.md")
    chinese = _readme_text("README_CN.md")

    for text in (english, chinese):
        for term in ("`query`", "`read`"):
            assert term in text
        assert "tmux" in text

    assert "13 tools" not in english
    assert "13 个工具" not in chinese
