import json
import logging
import time
import uuid

from starlette.datastructures import MutableHeaders
from starlette.types import Receive, Scope, Send


logger = logging.getLogger(
    "app.rag.observability"
)


class RagObservabilityMiddleware:
    """Trace RAG HTTP requests without logging payloads.

    This middleware:
    - Generates a server-controlled request ID
    - Measures HTTP request duration
    - Adds safe response headers
    - Records structured metadata
    - Never records request or response bodies
    """

    def __init__(self, app):
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        # Non-HTTP traffic is outside today's scope.
        if scope["type"] != "http":
            await self.app(
                scope,
                receive,
                send,
            )
            return

        # Only trace the RAG endpoint for now.
        if scope.get("path") != "/rag/ask":
            await self.app(
                scope,
                receive,
                send,
            )
            return

        request_id = uuid.uuid4().hex

        started = time.perf_counter()

        # ASGI scope is shared by middleware and
        # Starlette's Request.state interface.
        state = scope.setdefault("state", {})

        state["request_id"] = request_id

        http_status = 500

        async def send_with_trace(message):
            nonlocal http_status

            if message["type"] == "http.response.start":
                http_status = message["status"]

                duration_ms = (
                    time.perf_counter() - started
                ) * 1000

                headers = MutableHeaders(
                    scope=message
                )

                headers["X-Request-ID"] = request_id

                headers["X-Response-Time-Ms"] = (
                    f"{duration_ms:.3f}"
                )

            await send(message)

        try:
            await self.app(
                scope,
                receive,
                send_with_trace,
            )

        finally:
            elapsed_ms = (
                time.perf_counter() - started
            ) * 1000

            rag_status = state.get(
                "rag_status"
            )

            if rag_status is None:
                if http_status == 422:
                    rag_status = "validation_error"
                else:
                    rag_status = "unhandled_error"

            # All fields are server-controlled.
            # Never include question, answer, raw URL,
            # exception message, API key or credentials.
            event = {
                "event": "rag_request",
                "request_id": request_id,
                "method": scope["method"],
                "route": "/rag/ask",
                "http_status": http_status,
                "rag_status": rag_status,
                "retrieved_count": state.get(
                    "retrieved_count"
                ),
                "model_called": state.get(
                    "model_called"
                ),
                "error_code": state.get(
                    "error_code"
                ),
                "duration_ms": round(
                    elapsed_ms,
                    3,
                ),
            }

            logger.info(
                "rag_request %s",
                json.dumps(
                    event,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            )
