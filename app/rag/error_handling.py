import logging

from dataclasses import dataclass

from fastapi.responses import JSONResponse

from openai import (
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
    APIStatusError,
)

from app.rag.api_schemas import RagErrorResponse

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class ErrorSpec:
    http_status: int
    code: str
    message: str
    retryable: bool

MODEL_TIMEOUT = ErrorSpec(
    http_status=504,
    code="MODEL_TIMEOUT",
    message="模型响应超时，请稍后重试。",
    retryable=True,
)

MODEL_UNAVAILABLE = ErrorSpec(
    http_status=503,
    code="MODEL_UNAVAILABLE",
    message="模型服务暂时不可用，请稍后重试。",
    retryable=True,
)

MODEL_RATE_LIMITED = ErrorSpec(
    http_status=503,
    code="MODEL_RATE_LIMITED",
    message="模型服务当前繁忙，请稍后重试。",
    retryable=True,
)


SERVICE_UNAVAILABLE = ErrorSpec(
    http_status=503,
    code="SERVICE_UNAVAILABLE",
    message="RAG服务暂时不可用，请稍后重试。",
    retryable=True,
)

def classify_exception(
    exc: Exception,
) -> ErrorSpec:
    """Map internal exceptions to safe public errors."""

    # SDK timeout is also a connection-error subclass.
    # Timeout must therefore be checked first.
    if isinstance(
        exc,
        (APITimeoutError, TimeoutError),
    ):
        return MODEL_TIMEOUT

    if isinstance(exc, RateLimitError):
        return MODEL_RATE_LIMITED

    if isinstance(
        exc,
        (APIConnectionError, ConnectionError),
    ):
        return MODEL_UNAVAILABLE

    # Other upstream status errors are deliberately
    # not exposed verbatim to HTTP clients.
    if isinstance(exc, APIStatusError):
        return MODEL_UNAVAILABLE

    return SERVICE_UNAVAILABLE


def error_response(
    spec: ErrorSpec,
) -> JSONResponse:
    """Build a sanitized, stable HTTP response."""

    payload = RagErrorResponse(
        status="failed",
        code=spec.code,
        message=spec.message,
        retryable=spec.retryable,
    )

    headers = {
        "Cache-Control": "no-store",
    }

    if spec.code == "MODEL_RATE_LIMITED":
        # Teaching example: a local retry hint,
        # not the provider's real Retry-After value.
        headers["Retry-After"] = "3"

    return JSONResponse(
        status_code=spec.http_status,
        content=payload.model_dump(),
        headers=headers,
    )


def handle_rag_exception(
    exc: Exception,
) -> JSONResponse:
    """Log only the exception type and hide raw details."""

    spec = classify_exception(exc)

    logger.warning(
        "RAG request failed: exception_type=%s, code=%s",
        type(exc).__name__,
        spec.code,
    )

    return error_response(spec)


def handle_legacy_failed_result() -> JSONResponse:
    """Handle errors already swallowed by Day31 run_rag()."""

    logger.warning(
        "RAG request returned failed status"
    )

    return error_response(
        SERVICE_UNAVAILABLE
    )