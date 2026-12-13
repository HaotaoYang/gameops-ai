import hmac
import json
import os
import re

from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request
from fastapi.security import (
    HTTPBearer,
    HTTPAuthorizationCredentials,
)


bearer_scheme = HTTPBearer(
    auto_error=False
)


@dataclass(frozen=True)
class CachePrincipal:
    # Assigned only by trusted server-side mapping.
    scope: str
    authorization_revision: str


def fail_auth_config(request: Request) -> None:
    """Reject invalid server config without leaking details."""

    request.state.rag_status = "failed"
    request.state.error_code = "AUTH_CONFIG_UNAVAILABLE"

    raise HTTPException(
        status_code=503,
        detail="认证服务暂时不可用",
    )

def get_token_scopes(
    request: Request
) -> dict[str, str]:
    """Load the current server-controlled token mapping."""

    raw = os.getenv(
        "RAG_CACHED_TOKENS_JSON",
        "{}",
    )

    try:
        mapping = json.loads(raw)
    except json.JSONDecodeError:
        fail_auth_config(request)

    if not isinstance(mapping, dict):
        fail_auth_config(request)

    for token, scope in mapping.items():
        if (
            not isinstance(token, str)
            or len(token) < 16
            or not isinstance(scope, str)
            or not scope.strip()
        ):
            fail_auth_config(request)

    return mapping


def get_cache_principal(
    request: Request,
    credentials: (
        HTTPAuthorizationCredentials | None
    ) = Depends(bearer_scheme),
    token_scopes: dict[str, str] = Depends(
        get_token_scopes
    ),
) -> CachePrincipal:
    """Authenticate and derive a trusted cache namespace."""

    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="未认证的请求",
            headers={
                "WWW-Authenticate": "Bearer",
            },
        )

    matched_scope = None

    for token, scope in token_scopes.items():
        if hmac.compare_digest(
            credentials.credentials,
            token,
        ):
            matched_scope = scope

    if matched_scope is None:
        raise HTTPException(
            status_code=401,
            detail="未认证的请求",
            headers={
                "WWW-Authenticate": "Bearer",
            },
        )

    revision = os.getenv(
        "RAG_AUTHORIZATION_REVISION",
        "authz-v1",
    )

    if re.fullmatch(
        r"[A-Za-z0-9._-]{1,64}",
        revision,
    ) is None:
        fail_auth_config(request)

    return CachePrincipal(
        scope=matched_scope,
        authorization_revision=revision,
    )