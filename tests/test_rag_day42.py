import json
import logging
import threading
import time

from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from app.main import app

from app.rag.api import get_rag_service
from app.rag.cache_auth import get_token_scopes

from app.rag.cached_api import (
    get_singleflight_service,
)

from app.rag.service import RagService

from app.rag.answer_cache import TTLAnswerCache

from app.rag.singleflight import (
    SingleFlightCachedRagService,
)

from app.rag.rag_agent import (
    RagResult,
    RagSource,
)

from app.rag.metrics import (
    parse_trace_line,
    summarize_rag_metrics,
)


ROOT = Path(__file__).resolve().parents[1]

QUESTION = "50级玩家可以参加什么活动？"

TOKEN_A = "test-only-token-tenant-a-123456"
TOKEN_B = "test-only-token-tenant-b-123456"

TOKEN_SCOPES = {
    TOKEN_A: "tenant-a",
    TOKEN_B: "tenant-b",
}


def make_model(answer):
    model = Mock()

    model.responses.create.return_value = (
        SimpleNamespace(
            output_text=answer,
        )
    )

    return model


def make_wrapper(answer=None):
    if answer is None:
        answer = (
            "50级玩家可以参加周末挑战活动。"
            "[资料1]"
        )

    model = make_model(answer)

    service = RagService.from_directory(
        ROOT / "data" / "knowledge",
        client=model,
    )

    cache = TTLAnswerCache(
        ttl_seconds=60,
        max_entries=100,
    )

    wrapper = SingleFlightCachedRagService(
        service,
        cache,
        knowledge_version="kb-test-v1",
        generation_profile="day42-test",
    )

    return wrapper, model


@contextmanager
def client_with(service):
    app.dependency_overrides[
        get_singleflight_service
    ] = lambda: service

    app.dependency_overrides[
        get_token_scopes
    ] = lambda: TOKEN_SCOPES

    try:
        with TestClient(app) as http:
            yield http
    finally:
        app.dependency_overrides.pop(
            get_singleflight_service,
            None,
        )

        app.dependency_overrides.pop(
            get_token_scopes,
            None,
        )


def auth_headers(token=TOKEN_A):
    return {
        "Authorization": f"Bearer {token}",
    }


def ask(
    http,
    *,
    token=TOKEN_A,
    question=QUESTION,
    top_k=3,
):
    return http.post(
        "/rag/ask-cached",
        headers=auth_headers(token),
        json={
            "question": question,
            "top_k": top_k,
        },
    )


def trace_events(caplog):
    events = []

    for record in caplog.records:
        if record.name != "app.rag.observability":
            continue

        parsed = parse_trace_line(
            record.getMessage()
        )

        if parsed is not None:
            events.append(parsed)

    return events


# 1. Missing credentials are rejected.
def test_day42_missing_token_returns_401(caplog):
    caplog.set_level(
        logging.INFO,
        logger="app.rag.observability",
    )

    wrapper, model = make_wrapper()

    with client_with(wrapper) as http:
        response = http.post(
            "/rag/ask-cached",
            json={
                "question": QUESTION,
            },
        )

    assert response.status_code == 401

    assert response.headers[
        "www-authenticate"
    ] == "Bearer"

    assert "X-Request-ID" in response.headers

    model.responses.create.assert_not_called()

    event = trace_events(caplog)[0]

    assert event["rag_status"] == "auth_error"
    assert event["cache_hit"] is None
    assert event["model_called"] is None


# 2. An invalid token is rejected.
def test_day42_wrong_token_returns_401():
    wrapper, model = make_wrapper()

    with client_with(wrapper) as http:
        response = ask(
            http,
            token="invalid-credential-123456",
        )

    assert response.status_code == 401

    model.responses.create.assert_not_called()

    assert wrapper.stats().leaders == 0


# 3. Same authenticated scope gets a cache hit.
def test_day42_http_cache_hit():
    wrapper, model = make_wrapper()

    with client_with(wrapper) as http:
        first = ask(http)
        second = ask(http)

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.headers["X-Cache-Hit"] == "false"
    assert second.headers["X-Cache-Hit"] == "true"

    assert (
        second.headers["X-Shared-Flight"]
        == "false"
    )

    assert (
        second.headers["cache-control"]
        == "private, no-store"
    )

    assert first.json()["status"] == "answered"

    assert (
        second.json()["answer"]
        == first.json()["answer"]
    )

    assert len(second.json()["sources"]) == 1

    model.responses.create.assert_called_once()


# 4. Different authorized scopes are isolated.
def test_day42_cross_scope_cache_isolation():
    wrapper, model = make_wrapper()

    with client_with(wrapper) as http:
        first = ask(
            http,
            token=TOKEN_A,
        )

        second = ask(
            http,
            token=TOKEN_B,
        )

        third = ask(
            http,
            token=TOKEN_A,
        )

    assert first.headers["X-Cache-Hit"] == "false"
    assert second.headers["X-Cache-Hit"] == "false"
    assert third.headers["X-Cache-Hit"] == "true"

    assert model.responses.create.call_count == 2


# 5. Different Top-K values cannot share a hit.
def test_day42_http_top_k_isolation():
    wrapper, model = make_wrapper()

    with client_with(wrapper) as http:
        first = ask(http, top_k=3)
        second = ask(http, top_k=2)
        third = ask(http, top_k=3)

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.headers["X-Cache-Hit"] == "false"
    assert second.headers["X-Cache-Hit"] == "false"
    assert third.headers["X-Cache-Hit"] == "true"

    assert model.responses.create.call_count == 2


# 6. Invalid inputs still return 422 and
# generate Day38-compatible trace metadata.
def test_day42_validation_and_trace(caplog):
    caplog.set_level(
        logging.INFO,
        logger="app.rag.observability",
    )

    wrapper, model = make_wrapper()

    with client_with(wrapper) as http:
        response = ask(
            http,
            question="   ",
        )

    assert response.status_code == 422

    assert response.headers.get("X-Request-ID")

    model.responses.create.assert_not_called()

    event = trace_events(caplog)[0]

    assert event["rag_status"] == (
        "validation_error"
    )

    assert event["cache_hit"] is None

    metrics = summarize_rag_metrics([event])

    assert metrics.client_error_count == 1
    assert metrics.cache_observed_count == 0


# 7. Insufficient evidence remains uncached.
def test_day42_insufficient_evidence_not_cached():
    wrapper, model = make_wrapper()

    with client_with(wrapper) as http:
        first = ask(
            http,
            question=(
                "火星基地的具体坐标是多少？"
            ),
        )

        second = ask(
            http,
            question=(
                "火星基地的具体坐标是多少？"
            ),
        )

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json()["status"] == (
        "insufficient_evidence"
    )

    assert second.headers["X-Cache-Hit"] == "false"

    assert wrapper._cache.stats().entries == 0

    model.responses.create.assert_not_called()


# 8. Invalid model citations are not cached.
def test_day42_rejected_answer_not_cached():
    wrapper, model = make_wrapper(
        "50级可以参加周末挑战活动。[资料9]"
    )

    with client_with(wrapper) as http:
        first = ask(http)
        second = ask(http)

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json()["status"] == "rejected"

    assert second.headers["X-Cache-Hit"] == "false"

    assert model.responses.create.call_count == 2

    assert wrapper._cache.stats().entries == 0


# 9. Timeout and legacy failure must preserve
# Day37 safe HTTP behavior.
def test_day42_failed_requests_not_cached():
    class TimeoutService:
        def ask(self, question, *, top_k=3):
            raise TimeoutError(
                "api_key=sk-example-secret"
            )

    class FailedService:
        def ask(self, question, *, top_k=3):
            return RagResult(
                status="failed",
                answer="internal secret",
                sources=(),
                retrieved_count=0,
                model_called=True,
                issues=("internal secret",),
            )

    timeout_wrapper = SingleFlightCachedRagService(
        TimeoutService(),
        TTLAnswerCache(),
        knowledge_version="kb-v1",
        generation_profile="profile-v1",
    )

    failed_wrapper = SingleFlightCachedRagService(
        FailedService(),
        TTLAnswerCache(),
        knowledge_version="kb-v1",
        generation_profile="profile-v1",
    )

    with client_with(timeout_wrapper) as http:
        timeout = ask(http)

    with client_with(failed_wrapper) as http:
        failed = ask(http)

    assert timeout.status_code == 504
    assert failed.status_code == 503

    assert timeout.json()["code"] == "MODEL_TIMEOUT"

    assert failed.json()["code"] == (
        "SERVICE_UNAVAILABLE"
    )

    assert "secret" not in timeout.text
    assert "secret" not in failed.text

    assert timeout_wrapper._cache.stats().entries == 0
    assert failed_wrapper._cache.stats().entries == 0


# 10. Concurrent HTTP calls must share one
# leader and preserve trace metrics.
def test_day42_concurrent_http_singleflight(caplog):
    caplog.set_level(
        logging.INFO,
        logger="app.rag.observability",
    )

    class BlockingService:
        def __init__(self):
            self.lock = threading.Lock()
            self.calls = 0
            self.started = threading.Event()
            self.release = threading.Event()

        def ask(self, question, *, top_k=3):
            with self.lock:
                self.calls += 1

            self.started.set()

            if not self.release.wait(timeout=5):
                raise TimeoutError(
                    "Mock was not released"
                )

            return RagResult(
                status="answered",
                answer="周末挑战活动。[资料1]",
                sources=(
                    RagSource(
                        reference="资料1",
                        source="活动规则.md",
                        heading="周末挑战活动",
                        chunk_id="mock-chunk-1",
                        score=10.0,
                    ),
                ),
                retrieved_count=1,
                model_called=True,
                issues=(),
            )

    model = BlockingService()

    wrapper = SingleFlightCachedRagService(
        model,
        TTLAnswerCache(),
        knowledge_version="kb-test-v1",
        generation_profile="day42-concurrency",
    )

    with client_with(wrapper) as http:
        with ThreadPoolExecutor(
            max_workers=6
        ) as pool:
            first = pool.submit(
                ask,
                http,
            )

            try:
                assert model.started.wait(timeout=3)

                others = [
                    pool.submit(
                        ask,
                        http,
                    )
                    for _ in range(5)
                ]

                deadline = time.monotonic() + 3

                while (
                    wrapper.stats().shared_waits < 5
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.002)

                assert wrapper.stats().shared_waits == 5

            finally:
                model.release.set()

            responses = [
                first.result(timeout=3),
                *[
                    task.result(timeout=3)
                    for task in others
                ],
            ]

        # Once complete, the next request is a real
        # cache hit rather than a shared flight.
        cached = ask(http)

    assert model.calls == 1

    assert all(
        response.status_code == 200
        for response in responses
    )

    assert sum(
        response.headers["X-Shared-Flight"]
        == "true"
        for response in responses
    ) == 5

    assert sum(
        response.headers["X-Cache-Hit"]
        == "true"
        for response in responses
    ) == 0

    assert cached.headers["X-Cache-Hit"] == "true"

    events = trace_events(caplog)

    assert len(events) == 7

    metrics = summarize_rag_metrics(events)

    assert metrics.total_requests == 7

    assert metrics.shared_flight_count == 5
    assert metrics.cache_hit_count == 1
    assert metrics.cache_observed_count == 7

    assert metrics.model_called_true == 1
    assert metrics.model_called_false == 6

    assert wrapper.stats().in_flight == 0