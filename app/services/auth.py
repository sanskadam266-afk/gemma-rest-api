"""
Authentication service – API keys + JWT tokens.

API keys are stored in-memory for this demo; swap in a database for
production (Postgres, DynamoDB, etc.).
"""
from __future__ import annotations

import hashlib
import secrets
import time
from datetime import datetime, timezone
from typing import Optional

from app.config import APITier, Settings, get_settings
from app.exceptions import AuthenticationError, AuthorizationError


class APIKeyRecord:
    __slots__ = (
        "key_id", "key_hash", "name", "tier",
        "created_at", "last_used", "request_count",
        "rate_limit_override", "allowed_models",
    )

    def __init__(
        self,
        key_id: str,
        key_hash: str,
        name: str,
        tier: APITier,
        rate_limit_override: Optional[int] = None,
        allowed_models: Optional[list[str]] = None,
    ):
        self.key_id = key_id
        self.key_hash = key_hash
        self.name = name
        self.tier = tier
        self.created_at = datetime.now(timezone.utc)
        self.last_used: Optional[datetime] = None
        self.request_count: int = 0
        self.rate_limit_override = rate_limit_override
        self.allowed_models = allowed_models or ["*"]


class AuthService:
    """Manages API key creation, lookup, and JWT token minting."""

    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()
        self._keys: dict[str, APIKeyRecord] = {}   # key_hash → record
        self._id_map: dict[str, APIKeyRecord] = {}  # key_id → record

        # Bootstrap the master key
        self._bootstrap_master_key()

    # ── Internal helpers ─────────────────────────────────

    @staticmethod
    def _hash(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()

    def _bootstrap_master_key(self) -> None:
        key_hash = self._hash(self._settings.MASTER_API_KEY)
        record = APIKeyRecord(
            key_id="master",
            key_hash=key_hash,
            name="Master Key",
            tier=APITier.enterprise,
        )
        self._keys[key_hash] = record
        self._id_map["master"] = record

    # ── Public API ───────────────────────────────────────

    def create_key(
        self,
        name: str,
        tier: APITier = APITier.free,
        rate_limit_override: Optional[int] = None,
        allowed_models: Optional[list[str]] = None,
    ) -> tuple[str, APIKeyRecord]:
        """Issue a new API key. Returns (plaintext_key, record)."""
        raw_key = f"gem_{secrets.token_urlsafe(32)}"
        key_id = secrets.token_hex(8)
        key_hash = self._hash(raw_key)

        record = APIKeyRecord(
            key_id=key_id,
            key_hash=key_hash,
            name=name,
            tier=tier,
            rate_limit_override=rate_limit_override,
            allowed_models=allowed_models,
        )
        self._keys[key_hash] = record
        self._id_map[key_id] = record
        return raw_key, record

    def authenticate(self, api_key: Optional[str]) -> APIKeyRecord:
        """Validate an API key and return its record."""
        if not api_key:
            raise AuthenticationError("Missing X-API-Key header")

        key_hash = self._hash(api_key)
        record = self._keys.get(key_hash)

        if record is None:
            raise AuthenticationError("Invalid API key")

        record.last_used = datetime.now(timezone.utc)
        record.request_count += 1
        return record

    def get_rate_limit(self, record: APIKeyRecord) -> int:
        if record.rate_limit_override:
            return record.rate_limit_override
        return self._settings.rate_limit_for(record.tier)

    def check_model_access(self, record: APIKeyRecord, model: str) -> bool:
        if "*" in record.allowed_models:
            return True
        return model in record.allowed_models

    def list_keys(self) -> list[APIKeyRecord]:
        return list(self._id_map.values())

    # ── JWT (optional) ──────────────────────────────────

    def create_token(self, record: APIKeyRecord) -> str:
        """Create a short-lived JWT. Requires PyJWT."""
        try:
            import jwt
        except ImportError:
            raise AuthorizationError(
                "JWT support requires PyJWT: pip install PyJWT"
            )

        now = time.time()
        payload = {
            "sub": record.key_id,
            "tier": record.tier.value,
            "iat": now,
            "exp": now + self._settings.JWT_EXPIRY_MINUTES * 60,
        }
        return jwt.encode(
            payload,
            self._settings.JWT_SECRET or self._settings.MASTER_API_KEY,
            algorithm=self._settings.JWT_ALGORITHM,
        )

    def verify_token(self, token: str) -> dict:
        try:
            import jwt
        except ImportError:
            raise AuthorizationError("JWT support requires PyJWT")

        try:
            payload = jwt.decode(
                token,
                self._settings.JWT_SECRET or self._settings.MASTER_API_KEY,
                algorithms=[self._settings.JWT_ALGORITHM],
            )
            return payload
        except jwt.ExpiredSignatureError:
            raise AuthenticationError("Token has expired")
        except jwt.InvalidTokenError:
            raise AuthenticationError("Invalid token")


# Singleton
_auth_service: Optional[AuthService] = None


def get_auth_service() -> AuthService:
    global _auth_service
    if _auth_service is None:
        _auth_service = AuthService()
    return _auth_service
