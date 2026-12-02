"""API key generation, hashing, admin auth, and tenant authentication."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Tuple

from fastapi import Depends, Header, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.db.models import ApiKey, Tenant


def hash_api_key(raw_key: str) -> str:
    """Compute SHA-256 hex digest for storing API keys securely."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> Tuple[str, str, str]:
    """Generate (raw_key, key_prefix, key_hash) tuple."""
    token = secrets.token_urlsafe(32)
    raw_key = f"pos_live_{token}"
    prefix = raw_key[:14]
    return raw_key, prefix, hash_api_key(raw_key)


def get_db_session(request: Request):
    """Yield a request-scoped SQLAlchemy session."""
    session_factory = request.app.state.session_factory
    db: Session = session_factory()
    try:
        yield db
    finally:
        db.close()


def require_admin(
    request: Request,
    x_admin_secret: str | None = Header(default=None, alias="X-Admin-Secret"),
) -> None:
    """Verify administrative secret header for tenant provisioning endpoints."""
    expected = request.app.state.settings.admin_secret
    if not x_admin_secret or not hmac.compare_digest(x_admin_secret, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Admin-Secret header.",
        )


def require_tenant(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    db: Session = Depends(get_db_session),
) -> Tenant:
    """Authenticate X-API-Key, enforce tenant activity & rate limit, and return Tenant."""
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header.",
        )

    key_hash = hash_api_key(x_api_key)
    stmt = (
        select(ApiKey, Tenant)
        .join(Tenant, ApiKey.tenant_id == Tenant.tenant_id)
        .where(ApiKey.key_hash == key_hash)
    )
    row = db.execute(stmt).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )

    api_key, tenant = row
    if api_key.revoked_at is not None or not tenant.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="API key is revoked or tenant is inactive.",
        )

    cache = request.app.state.cache
    allowed = cache.allow_rate_limit(tenant.tenant_id, tenant.rate_limit_per_min)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded for tenant.",
        )

    request.state.tenant_id = tenant.tenant_id
    return tenant
