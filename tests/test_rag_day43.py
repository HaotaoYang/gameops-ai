import logging
import threading
import time

from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fastapi.testclient import TestClient

from app.main import app

from app.rag.api import get_rag_service

from app.rag.cache_auth import (
    get_token_scopes,
)

from app.rag.cached_api import (
    get_singleflight_service,
)

from app.rag.service import RagService

from app.rag.answer_cache import (
    TTLAnswerCache,
)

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

TOKEN_A = "test-only-day43-token-a-123456"
TOKEN_B = "test-only-day43-token-b-123456"


@pytest.fixture(autouse=True)
def fixed_auth_revision(monkeypatch):
    monkeypatch.setenv(
        "RAG_AUTHORIZATION_REVISION",
        "authz-test-v1",
    )


def make_wrapper():
    model = Mock()

    model.responses.create.return_value = (
        SimpleNamespace(
            output_text=(
                "50级玩家可以参加周末挑战活动。"
                "[资料1]"
            )
        )
    )

    rag = RagService.from_directory(
        ROOT / "data" / "knowledge",
        client=model,
    )

    wrapper = SingleFlightCachedRagService(
        rag,
        TTLAnswerCache(),
        knowledge_version="kb-v1",
        generation_profile="day43-test",
    )

    return wrapper, model


@contextmanager
def client_with(
    wrapper,
    *,
    mapping=None,
    override_scopes=True,
):
    if mapping is None:
        mapping = {
            TOKEN_A: "tenant-a",
            TOKEN_B: "tenant-b",
        }

    app.dependency_overrides[
        get_singleflight_service
    ] = lambda: wrapper

    if override_scopes:
        app.dependency_overrides[
            get_token_scopes
        ] = lambda: mapping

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


def ask(
    http,
    *,
    token=TOKEN_A,
    question=QUESTION,
    top_k=3,
):
    return http.post(
        "/rag/ask-cached",
        headers={
            "Authorization": f"Bearer {token}",
        },
        json={
            "question": question,
            "top_k": top_k,
        },
    )


def get_events(caplog):
    events = []

    for record in caplog.records:
        if record.name != "app.rag.observability":
            continue

        event = parse_trace_line(
            record.getMessage()
        )

        if event is not None:
            events.append(event)

    return events


# 1. HTTP cached response exposes the
# execution metadata of THIS request.
def test_day43_execution_metadata():
    wrapper, model = make_wrapper()

    with client_with(wrapper) as http:
        first = ask(http)
        second = ask(http)

    assert first.status_code == 200
    assert second.status_code == 200

    first_exec = first.json()["execution"]
    second_exec = second.json()["execution"]

    assert first_exec == {
        "cache_hit": False,
        "shared_flight": False,
        "model_called_this_request": True,
        "retrieved_count_this_request": 1,
    }

    assert second_exec == {
        "cache_hit": True,
        "shared_flight": False,
        "model_called_this_request": False,
        "retrieved_count_this_request": 0,
    }

    # Historical answer provenance is preserved.
    assert second.json()["model_called"] is True

    model.responses.create.assert_called_once()


# 2. Different authorized scopes remain isolated.
def test_day43_scope_isolation():
    wrapper, model = make_wrapper()

    with client_with(wrapper) as http:
        a1 = ask(http, token=TOKEN_A)
        b1 = ask(http, token=TOKEN_B)
        a2 = ask(http, token=TOKEN_A)

    assert a1.json()["execution"]["cache_hit"] is False
    assert b1.json()["execution"]["cache_hit"] is False
    assert a2.json()["execution"]["cache_hit"] is True

    assert model.responses.create.call_count == 2


# 3. A changed authorization revision
# must create a new cache namespace.
def test_day43_auth_revision_invalidates_hits(
    monkeypatch,
):
    wrapper, model = make_wrapper()

    with client_with(wrapper) as http:
        first = ask(http)
        cached = ask(http)

        monkeypatch.setenv(
            "RAG_AUTHORIZATION_REVISION",
            "authz-test-v2",
        )

        changed = ask(http)
        changed_again = ask(http)

    assert first.json()["execution"]["cache_hit"] is False
    assert cached.json()["execution"]["cache_hit"] is True

    assert changed.json()["execution"]["cache_hit"] is False
    assert changed_again.json()["execution"]["cache_hit"] is True

    assert model.responses.create.call_count == 2


# 4. Revoking a token blocks future access,
# even when that scope has a cached answer.
def test_day43_revoked_token_returns_401():
    wrapper, model = make_wrapper()

    mapping = {
        TOKEN_A: "tenant-a",
        TOKEN_B: "tenant-b",
    }

    with client_with(
        wrapper,
        mapping=mapping,
    ) as http:
        first = ask(http, token=TOKEN_A)

        mapping.pop(TOKEN_A)

        revoked = ask(http, token=TOKEN_A)

    assert first.status_code == 200
    assert revoked.status_code == 401

    assert revoked.headers["cache-control"] == (
        "private, no-store"
    )

    assert model.responses.create.call_count == 1


# 5. Unknown credentials must never
# access the cache service.
def test_day43_unknown_token_returns_401():
    wrapper, model = make_wrapper()

    with client_with(wrapper) as http:
        response = ask(
            http,
            token="unknown-day43-token-123456",
        )

    assert response.status_code == 401

    assert response.headers[
        "www-authenticate"
    ] == "Bearer"

    assert wrapper.stats().leaders == 0

    model.responses.create.assert_not_called()


# 6. Broken server configuration is HTTP 503,
# not a credential leak or unhandled traceback.
def test_day43_invalid_auth_configuration(
    monkeypatch,
):
    wrapper, model = make_wrapper()

    monkeypatch.setenv(
        "RAG_CACHED_TOKENS_JSON",
        "{invalid-json",
    )

    with client_with(
        wrapper,
        override_scopes=False,
    ) as http:
        malformed = ask(http)

    assert malformed.status_code == 503

    assert "invalid-json" not in malformed.text

    assert malformed.headers["cache-control"] == (
        "private, no-store"
    )

    monkeypatch.setenv(
        "RAG_AUTHORIZATION_REVISION",
        "invalid revision with spaces",
    )

    with client_with(wrapper) as http:
        bad_revision = ask(http)

    assert bad_revision.status_code == 503

    model.responses.create.assert_not_called()


# 7. Every response, including auth and
# validation failures, must disable HTTP caches.
def test_day43_all_responses_no_store():
    wrapper, model = make_wrapper()

    with client_with(wrapper) as http:
        success = ask(http)

        unauthenticated = http.post(
            "/rag/ask-cached",
            json={"question": QUESTION},
        )

        invalid = ask(
            http,
            question="   ",
        )

    assert success.status_code == 200
    assert unauthenticated.status_code == 401
    assert invalid.status_code == 422

    for response in [
        success,
        unauthenticated,
        invalid,
    ]:
        assert response.headers["cache-control"] == (
            "private, no-store"
        )

        assert response.headers.get(
            "X-Request-ID"
        )

    model.responses.create.assert_called_once()


# 8. Timeout and legacy failures still
# use the existing safe Day37 protocol.
def test_day43_error_handling_compatibility():
    class TimeoutService:
        def ask(self, question, *, top_k=3):
            raise TimeoutError(
                "secret upstream address"
            )

    class FailedService:
        def ask(self, question, *, top_k=3):
            return RagResult(
                status="failed",
                answer="secret internal failure",
                sources=(),
                retrieved_count=0,
                model_called=True,
                issues=("secret internal failure",),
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

    for response in [timeout, failed]:
        assert response.headers["cache-control"] == (
            "private, no-store"
        )

        assert "secret" not in response.text


# 9. Original /rag/ask remains compatible.
def test_day43_original_rag_api_unchanged():
    wrapper, model = make_wrapper()

    original_rag = wrapper._service

    app.dependency_overrides[
        get_rag_service
    ] = lambda: original_rag

    try:
        with TestClient(app) as http:
            response = http.post(
                "/rag/ask",
                json={
                    "question": QUESTION,
                    "top_k": 3,
                },
            )

        assert response.status_code == 200

        assert response.json()["status"] == "answered"

        assert "execution" not in response.json()

        assert "X-Cache-Hit" not in response.headers

    finally:
        app.dependency_overrides.pop(
            get_rag_service,
            None,
        )


# 10. Six concurrent authenticated requests
# share one calculation, with accurate
# execution metadata and trace metrics.
def test_day43_concurrent_http_execution(
    caplog,
):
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
                    "Mock leader timed out"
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
        knowledge_version="kb-v1",
        generation_profile="day43-concurrent",
    )

    with client_with(wrapper) as http:
        with ThreadPoolExecutor(
            max_workers=6
        ) as pool:
            first = pool.submit(ask, http)

            try:
                assert model.started.wait(timeout=3)

                others = [
                    pool.submit(ask, http)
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
                    future.result(timeout=3)
                    for future in others
                ],
            ]

        cached = ask(http)

    assert model.calls == 1

    assert all(
        response.status_code == 200
        for response in responses
    )

    assert sum(
        response.json()["execution"]["shared_flight"]
        for response in responses
    ) == 5

    assert sum(
        response.json()["execution"][
            "model_called_this_request"
        ]
        for response in responses
    ) == 1

    assert cached.json()["execution"]["cache_hit"] is True

    events = get_events(caplog)

    assert len(events) == 7

    metrics = summarize_rag_metrics(events)

    assert metrics.total_requests == 7
    assert metrics.shared_flight_count == 5
    assert metrics.cache_hit_count == 1

    assert metrics.model_called_true == 1
    assert metrics.model_called_false == 6

    assert wrapper.stats().in_flight == 0