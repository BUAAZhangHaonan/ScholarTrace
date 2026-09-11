from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application configuration loaded from environment variables.

    All settings can be overridden by setting environment variables
    with the prefix SCHOLARTRACE_, e.g. SCHOLARTRACE_API_PORT=9000.
    """

    # --- Paths ---
    data_dir: Path = Path("data")
    db_path: Path = Path("data/scholartrace.db")

    # --- API keys ---
    semantic_scholar_api_key: str = Field(default="", repr=False)
    semantic_scholar_api_keys: str = Field(default="", repr=False)  # Comma-separated for multi-key rotation
    openalex_mailto: str = ""
    crossref_mailto: str = ""

    # --- Query limits ---
    max_results_per_source_per_query: int = 200
    target_candidate_pool: int = 500
    max_fulltext_downloads: int = 50
    agent_candidate_limit: int = 200
    final_limit: int = 25

    # --- Ranking weights ---
    weight_relevance: float = 0.45
    weight_recency: float = 0.20
    weight_influence: float = 0.15
    weight_venue: float = 0.10
    weight_fulltext: float = 0.05
    weight_source_agreement: float = 0.05

    # --- DeepXiv settings ---
    deepxiv_tokens: str = Field(default="", repr=False)  # Comma-separated DeepXiv API tokens
    deepxiv_pool_size: int = 3
    deepxiv_auto_register: bool = False
    deepxiv_register_sdk_secret: str = Field(default="", repr=False)

    # --- BigModel GLM settings ---
    bigmodel_api_key: str = Field(default="", repr=False)
    bigmodel_base_url: str = "https://open.bigmodel.cn/api/coding/paas/v4/chat/completions"
    bigmodel_model: str = "glm-5-turbo"
    bigmodel_fallback_models: str = "glm-4.7,glm-4.6"
    llm_compression_model: str = "deepseek-flash"

    # --- Local Qwen settings (fallback backend) ---
    qwen_api_key: str = Field(default="", repr=False)
    qwen_base_url: str = "http://localhost:8000/v1/chat/completions"
    qwen_model: str = "Qwen/Qwen3.5-27B-GPTQ-Int4"

    # --- Retrieval timeout & retry ---
    retrieval_connector_timeout_seconds: float = 45.0   # per-connector timeout in fan-out
    retrieval_query_max_retries: int = 1                # retry count for failed queries
    retrieval_total_timeout_seconds: float = 300.0      # overall retrieval stage timeout

    # --- DeepSeek settings ---
    deepseek_api_key: str = Field(default="", repr=False)
    deepseek_base_url: str = "https://api.deepseek.com/v1/chat/completions"
    deepseek_model: str = "deepseek-flash"

    # --- Agent global selection ---
    stage2_model: str = "deepseek-flash"
    stage2_max_context_tokens: int = 100_000
    agent_total_timeout_seconds: float = 180.0      # MCP path agent stage timeout

    # --- Model pool ---
    glm_primary_max_concurrent: int = 5       # glm-5-turbo
    glm_fallback_max_concurrent: int = 20     # glm-4.7, glm-4.6
    deepseek_max_concurrent: int = 10         # deepseek
    qwen_max_concurrent: int = 10             # qwen
    model_pool_cooldown_seconds: float = 60.0  # cooldown after model error

    # --- Model path selection ---
    # DeepSeek Flash is the only automatic/default route. Pro and other
    # backends require explicit model_path selection; no cross-provider fallback.
    model_path: str = "deepseek_flash"
    deepseek_flash_model: str = "deepseek-flash"
    deepseek_flash_max_concurrent: int = 10
    glm_extended_models: str = "glm-4.5,glm-4.6"
    glm_extended_max_concurrent: int = 5

    # --- DeepXiv agent robustness ---
    deepxiv_agent_http_timeout_seconds: float = 5.0
    deepxiv_agent_total_timeout_seconds: float = 120.0
    deepxiv_agent_max_retries: int = 0
    deepxiv_agent_retry_backoff_seconds: float = 1.0
    deepxiv_agent_batch_size: int = 30
    deepxiv_agent_fallback_top_k: int = 20

    # --- Server settings ---
    shutdown_timeout_seconds: int = 30
    api_host: str = "127.0.0.1"
    api_port: int = 9000
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8001
    mcp_transport: str = "stdio"
    remote_access_enabled: bool = False
    access_token: str = Field(default="", repr=False)

    model_config = {
        "env_prefix": "SCHOLARTRACE_",
        "env_file": ".env",
        "env_file_encoding": "utf-8",
    }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a process-wide cached Settings instance.

    The Settings object reads environment variables / .env on first call only;
    subsequent calls return the same instance.  Callers must NOT mutate the
    returned object — any mutation will leak across callers for the lifetime
    of the process.  Tests that need a fresh Settings should construct
    ``Settings(...)`` directly rather than going through this helper, or call
    ``get_settings.cache_clear()`` to drop the cached singleton.
    """
    return Settings()
