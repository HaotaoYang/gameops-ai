import json
import logging
import uuid

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.rag.api import get_rag_service
from app.rag.service import RagService
from app.rag.rag_agent import RagResult


ROOT = Path(__file__).resolve().parents[1]

KNOWLEDGE_DIR = ROOT / "data" / "knowledge"

TRACE_LOGGER = "app.rag.observability"


class ErrorService:
    def __init__(self, error):
        self.error = error

    def ask(self, question, *, top_k=3):
        raise self.error


class ResultService:
    def __init__(self, result):
        self.result = result

    def ask(self, question, *, top_k=3):
        return self.result


def make_rag_service(answer):
    model = Mock()

    model.responses.create.return_value = (
        SimpleNamespace(
            output_text=answer
        )
    )

    return RagService.from_directory(
        KNOWLEDGE_DIR,
        client=model,
    )


@contextmanager
def api_client_with(service):
    app.dependency_overrides[get_rag_service] = (
        lambda: service
    )

    try:
        with TestClient(app) as http:
            yield http
    finally:
        app.dependency_overrides.pop(
            get_rag_service,
            None,
        )


def ask(http, question=None, **kwargs):
    return http.post(
        "/rag/ask",
        json={
            "question": (
                question
                if question is not None
                else "50级玩家可以参加什么活动？"
            ),
            **kwargs,
        },
    )


def trace_events(caplog):
    events = []

    for record in caplog.records:
        if record.name != TRACE_LOGGER:
            continue

        if not record.message.startswith(
            "rag_request "
        ):
            continue

        payload = record.message.removeprefix(
            "rag_request "
        )

        events.append(
            json.loads(payload)
        )

    return events


@pytest.fixture
def trace_logs(caplog):
    caplog.set_level(
        logging.INFO,
        logger=TRACE_LOGGER,
    )

    return caplog


# 1. A normal RAG request gets a unique ID,
# timing headers and a structured event.
def test_day38_normal_request_trace(trace_logs):
    service = make_rag_service(
        "50级玩家可以参加周末挑战活动。[资料1]"
    )

    with api_client_with(service) as http:
        response = ask(http)

    assert response.status_code == 200

    request_id = response.headers["X-Request-ID"]

    assert len(request_id) == 32

    uuid.UUID(hex=request_id)

    assert float(
        response.headers["X-Response-Time-Ms"]
    ) >= 0

    events = trace_events(trace_logs)

    assert len(events) == 1

    event = events[0]

    assert event["event"] == "rag_request"
    assert event["request_id"] == request_id

    assert event["http_status"] == 200
    assert event["rag_status"] == "answered"

    assert event["retrieved_count"] == 1
    assert event["model_called"] is True

    assert event["error_code"] is None
    assert event["duration_ms"] >= 0


# 2. Insufficient evidence is recorded without
# incorrectly marking a model call.
def test_day38_insufficient_evidence_trace(
    trace_logs,
):
    service = make_rag_service(
        "不应该使用这个Mock回答"
    )

    with api_client_with(service) as http:
        response = ask(
            http,
            "火星基地的具体坐标是多少？",
        )

    assert response.status_code == 200

    event = trace_events(trace_logs)[0]

    assert event["rag_status"] == (
        "insufficient_evidence"
    )

    assert event["retrieved_count"] == 0
    assert event["model_called"] is False


# 3. FastAPI validation failures are still
# traceable even before the route executes.
def test_day38_validation_error_trace(
    trace_logs,
):
    service = make_rag_service(
        "不应调用模型"
    )

    with api_client_with(service) as http:
        response = ask(
            http,
            "   ",
        )

    assert response.status_code == 422

    event = trace_events(trace_logs)[0]

    assert event["http_status"] == 422

    assert event["rag_status"] == (
        "validation_error"
    )

    assert event["retrieved_count"] is None
    assert event["model_called"] is None


# 4. A timeout is linked to its request ID.
def test_day38_timeout_trace(trace_logs):
    service = ErrorService(
        TimeoutError("secret timeout")
    )

    with api_client_with(service) as http:
        response = ask(http)

    assert response.status_code == 504

    event = trace_events(trace_logs)[0]

    assert event["request_id"] == (
        response.headers["X-Request-ID"]
    )

    assert event["http_status"] == 504
    assert event["rag_status"] == "failed"

    assert event["error_code"] == "MODEL_TIMEOUT"

    assert event["model_called"] is None


# 5. Connection failures remain HTTP 503.
def test_day38_connection_error_trace(
    trace_logs,
):
    service = ErrorService(
        ConnectionError("secret internal host")
    )

    with api_client_with(service) as http:
        response = ask(http)

    assert response.status_code == 503

    event = trace_events(trace_logs)[0]

    assert event["error_code"] == (
        "MODEL_UNAVAILABLE"
    )

    assert event["rag_status"] == "failed"


# 6. Legacy failed results retain useful
# metadata but never expose internal details.
def test_day38_legacy_failed_trace(trace_logs):
    service = ResultService(
        RagResult(
            status="failed",
            answer="secret internal failure",
            sources=(),
            retrieved_count=1,
            model_called=True,
            issues=("secret internal failure",),
        )
    )

    with api_client_with(service) as http:
        response = ask(http)

    assert response.status_code == 503

    event = trace_events(trace_logs)[0]

    assert event["error_code"] == (
        "SERVICE_UNAVAILABLE"
    )

    assert event["retrieved_count"] == 1
    assert event["model_called"] is True

    assert "secret internal failure" not in (
        trace_logs.text
    )

    assert "secret internal failure" not in (
        response.text
    )


# 7. Two requests must never reuse the same
# server-generated request ID.
def test_day38_request_ids_are_unique(
    trace_logs,
):
    service = make_rag_service(
        "50级玩家可以参加周末挑战活动。[资料1]"
    )

    with api_client_with(service) as http:
        first = ask(http)
        second = ask(http)

    first_id = first.headers["X-Request-ID"]
    second_id = second.headers["X-Request-ID"]

    assert first_id != second_id

    events = trace_events(trace_logs)

    assert len(events) == 2

    assert {
        event["request_id"]
        for event in events
    } == {first_id, second_id}


# 8. Do not trust user-supplied request IDs.
def test_day38_client_cannot_choose_trace_id(
    trace_logs,
):
    service = make_rag_service(
        "50级玩家可以参加周末挑战活动。[资料1]"
    )

    with api_client_with(service) as http:
        response = http.post(
            "/rag/ask",
            headers={
                "X-Request-ID": "attacker-controlled-id"
            },
            json={
                "question": (
                    "50级玩家可以参加什么活动？"
                )
            },
        )

    request_id = response.headers["X-Request-ID"]

    assert request_id != "attacker-controlled-id"

    assert trace_events(trace_logs)[0][
        "request_id"
    ] == request_id


# 9. Never log raw question text or
# raw exception messages.
def test_day38_sensitive_content_not_logged(
    trace_logs,
):
    secret = "api_key=sk-day38-example-secret"

    service = ErrorService(
        RuntimeError(secret)
    )

    with api_client_with(service) as http:
        response = ask(
            http,
            (
                "50级玩家可以参加什么活动？ "
                + secret
            ),
        )

    assert response.status_code == 503

    assert secret not in trace_logs.text
    assert secret not in response.text

    events = trace_events(trace_logs)

    assert len(events) == 1

    assert events[0]["error_code"] == (
        "SERVICE_UNAVAILABLE"
    )

    assert "question" not in events[0]
    assert "answer" not in events[0]


# 10. Unrelated endpoints keep their original
# behavior and do not create RAG trace events.
def test_day38_other_endpoints_unchanged(
    trace_logs,
):
    service = make_rag_service(
        "50级玩家可以参加周末挑战活动。[资料1]"
    )

    with api_client_with(service) as http:
        health = http.get("/health")

        players = http.get(
            "/servers/3/players"
        )

    assert health.status_code == 200
    assert players.status_code == 200

    assert len(players.json()) == 3

    assert trace_events(trace_logs) == []

    assert "X-Request-ID" not in health.headers