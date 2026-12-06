from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx

from fastapi.testclient import TestClient

from openai import (
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
)

from app.main import app
from app.rag.api import get_rag_service
from app.rag.service import RagService
from app.rag.rag_agent import RagResult
from app.rag.rag_prompt import INSUFFICIENT_ANSWER


ROOT = Path(__file__).resolve().parents[1]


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


def make_model(answer):
    mock = Mock()

    mock.responses.create.return_value = (
        SimpleNamespace(
            output_text=answer
        )
    )

    return mock


def real_rag_with_mock_model(answer):
    return RagService.from_directory(
        ROOT / "data" / "knowledge",
        client=make_model(answer),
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


def ask(http, question=None):
    return http.post(
        "/rag/ask",
        json={
            "question": (
                question
                or "50级玩家可以参加什么活动？"
            )
        },
    )


# 1. Normal API success remains unchanged.
def test_day37_normal_answer_preserved():
    service = real_rag_with_mock_model(
        "50级玩家可以参加周末挑战活动。[资料1]"
    )

    with api_client_with(service) as http:
        response = ask(http)

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == "answered"
    assert body["model_called"] is True
    assert len(body["sources"]) == 1


# 2. No-evidence behavior remains unchanged.
def test_day37_insufficient_evidence_preserved():
    service = real_rag_with_mock_model(
        "这个回答不应该被使用"
    )

    with api_client_with(service) as http:
        response = ask(
            http,
            "火星基地的具体坐标是多少？",
        )

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == (
        "insufficient_evidence"
    )

    assert body["answer"] == INSUFFICIENT_ANSWER
    assert body["model_called"] is False
    assert body["sources"] == []


# 3. Invalid requests and existing endpoints
# still behave correctly.
def test_day37_existing_http_contracts():
    service = real_rag_with_mock_model(
        "50级玩家可以参加周末挑战活动。[资料1]"
    )

    with api_client_with(service) as http:
        assert http.get("/health").status_code == 200

        players = http.get(
            "/servers/3/players"
        )

        assert players.status_code == 200
        assert len(players.json()) == 3

        invalid = http.post(
            "/rag/ask",
            json={
                "question": "   "
            },
        )

    assert invalid.status_code == 422


# 4. Invalid citations remain rejected,
# not mistaken for infrastructure errors.
def test_day37_rejected_answer_preserved():
    service = real_rag_with_mock_model(
        "50级玩家可以参加周末挑战活动。[资料9]"
    )

    with api_client_with(service) as http:
        response = ask(http)

    assert response.status_code == 200
    assert response.json()["status"] == "rejected"


# 5. Legacy failed result becomes HTTP 503.
def test_day37_legacy_failed_result():
    service = ResultService(
        RagResult(
            status="failed",
            answer="secret internal exception",
            sources=(),
            retrieved_count=1,
            model_called=True,
            issues=("secret internal exception",),
        )
    )

    with api_client_with(service) as http:
        response = ask(http)

    assert response.status_code == 503

    body = response.json()

    assert body["status"] == "failed"
    assert body["code"] == "SERVICE_UNAVAILABLE"
    assert body["retryable"] is True

    assert "secret" not in response.text
    assert response.headers["cache-control"] == (
        "no-store"
    )


# 6. Python timeout is classified as HTTP 504.
def test_day37_python_timeout():
    service = ErrorService(
        TimeoutError(
            "secret host timeout"
        )
    )

    with api_client_with(service) as http:
        response = ask(http)

    assert response.status_code == 504
    assert response.json()["code"] == "MODEL_TIMEOUT"

    assert "secret" not in response.text


# 7. OpenAI SDK timeout is also HTTP 504.
def test_day37_sdk_timeout():
    request = httpx.Request(
        "POST",
        "https://example.com/v1/responses",
    )

    service = ErrorService(
        APITimeoutError(request=request)
    )

    with api_client_with(service) as http:
        response = ask(http)

    assert response.status_code == 504

    assert response.json()["code"] == "MODEL_TIMEOUT"


# 8. OpenAI SDK connection error maps to 503.
def test_day37_sdk_connection_failure():
    request = httpx.Request(
        "POST",
        "https://example.com/v1/responses",
    )

    service = ErrorService(
        APIConnectionError(
            request=request,
            message="secret upstream address",
        )
    )

    with api_client_with(service) as http:
        response = ask(http)

    assert response.status_code == 503

    assert response.json()["code"] == (
        "MODEL_UNAVAILABLE"
    )

    assert "secret" not in response.text


# 9. SDK rate limits get a safe and stable code.
def test_day37_rate_limit():
    request = httpx.Request(
        "POST",
        "https://example.com/v1/responses",
    )

    upstream = httpx.Response(
        429,
        request=request,
    )

    service = ErrorService(
        RateLimitError(
            "secret provider account",
            response=upstream,
            body={
                "error": {
                    "message": "secret provider account"
                }
            },
        )
    )

    with api_client_with(service) as http:
        response = ask(http)

    assert response.status_code == 503

    assert response.json()["code"] == (
        "MODEL_RATE_LIMITED"
    )

    assert response.headers["retry-after"] == "3"

    assert "secret" not in response.text


# 10. Unexpected exceptions never reveal
# credentials or raw internal messages.
def test_day37_unexpected_error_is_sanitized():
    secret = "api_key=sk-example-secret"

    service = ErrorService(
        RuntimeError(secret)
    )

    with api_client_with(service) as http:
        response = ask(http)

    assert response.status_code == 503

    assert response.json() == {
        "status": "failed",
        "code": "SERVICE_UNAVAILABLE",
        "message": (
            "RAG服务暂时不可用，请稍后重试。"
        ),
        "retryable": True,
    }

    assert secret not in response.text