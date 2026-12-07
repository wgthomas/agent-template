"""Agent configuration via environment variables.

=== CUSTOMIZATION POINT ===
Add backend-specific settings for your agent's domain.
All fields prefixed with AGENT_ in environment variables.

Examples:
  AGENT_LLM_BASE_URL=http://my-llm:8000/v1
  AGENT_BACKEND_URL=http://my-api:8000
  AGENT_AGENT_NAME=My Agent
"""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentConfig(BaseSettings):
    """Agent configuration — extend with backend-specific fields."""

    model_config = SettingsConfigDict(
        env_prefix="AGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM Settings (OpenAI-compatible endpoint) ────────────────────────
    llm_base_url: str = "http://localhost:1234/v1"
    llm_model: str = "local-model"
    llm_api_key: str = "not-needed"
    llm_max_tokens: int = 4096
    llm_temperature: float = 0.1

    # ── Backend API ──────────────────────────────────────────────────────
    # URL of the service your agent talks to.
    # For cyber-memory: http://localhost:8000
    # For another REST service: http://my-service:8080
    # For any REST API your tools wrap.
    backend_url: str = "http://localhost:8000"
    backend_timeout: int = 120

    # ── Agent Identity ───────────────────────────────────────────────────
    agent_name: str = "Agent"
    agent_description: str = "AI-powered assistant"
    max_tool_iterations: int = 10

    # ── Logging ──────────────────────────────────────────────────────────
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


def load_config() -> AgentConfig:
    """Load configuration from environment and .env file."""
    return AgentConfig()
