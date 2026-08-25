"""
Centralized configuration with validation.
Uses pydantic-settings so every env var is type-checked at startup.
"""
from __future__ import annotations

import secrets
from enum import Enum
from functools import lru_cache
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    development = "development"
    staging = "staging"
    production = "production"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── App ──────────────────────────────────────────────
    APP_NAME: str = "Gemma REST API"
    APP_VERSION: str = "2.0.0"
    ENVIRONMENT: Environment = Environment.development
    PORT: int = 8000
    DEBUG: bool = False

    # ── LLM ──────────────────────────────────────────────
    GEMMA_API_KEY: str = ""
    GEMMA_MODEL: str = "gemma-2-27b-it"
    GEMMA_TIMEOUT: int = 120          # seconds
    GEMMA_CONNECT_TIMEOUT: int = 10
    GEMMA_MAX_RETRIES: int = 3

    # ── Auth ─────────────────────────────────────────────
    MASTER_API_KEY: str = Field(default_factory=lambda: secrets.token_urlsafe(32))
    JWT_SECRET: Optional[str] = None
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRY_MINUTES: int = 60

    # ── Rate limiting ────────────────────────────────────
    RATE_LIMIT_FREE: int = 20         # requests per minute
    RATE_LIMIT_PRO: int = 100
    RATE_LIMIT_ENTERPRISE: int = 500
    RATE_LIMIT_WINDOW: int = 60       # seconds

    # ── Caching ──────────────────────────────────────────
    CACHE_ENABLED: bool = True
    CACHE_TTL: int = 300              # seconds
    CACHE_MAX_SIZE: int = 1024

    # ── Guardrails ───────────────────────────────────────
    GUARDRAILS_ENABLED: bool = True
    MAX_PROMPT_LENGTH: int = 20000
    BLOCKED_PATTERNS: list[str] = Field(default_factory=list)

    # ── CORS ─────────────────────────────────────────────
    CORS_ORIGINS: list[str] = Field(default=["*"])

    @field_validator("MASTER_API_KEY")
    @classmethod
    def validate_master_key(cls, v: str) -> str:
        if not v:
            raise ValueError("MASTER_API_KEY must not be empty")
        return v

    @property
    def gemma_url(self) -> str:
        return (
            f"https://generativelanguage.googleapis.com/v1beta/"
            f"models/{self.GEMMA_MODEL}:generateContent"
        )

    @property
    def gemma_stream_url(self) -> str:
        return (
            f"https://generativelanguage.googleapis.com/v1beta/"
            f"models/{self.GEMMA_MODEL}:streamGenerateContent?alt=sse"
        )

    def rate_limit_for(self, tier: "APITier") -> int:
        return {
            "free": self.RATE_LIMIT_FREE,
            "pro": self.RATE_LIMIT_PRO,
            "enterprise": self.RATE_LIMIT_ENTERPRISE,
        }.get(tier, self.RATE_LIMIT_FREE)


class APITier(str, Enum):
    free = "free"
    pro = "pro"
    enterprise = "enterprise"


@lru_cache
def get_settings() -> Settings:
    return Settings()
