from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fastapi.testclient import TestClient

from app.main import app

from app.rag.api import get_rag_service

from app.rag.service import RagService

from app.rag.rag_prompt import INSUFFICIENT_ANSWER


ROOT = Path(__file__).resolve().parents[1]

KNOWLEDGE_DIR = ROOT / "data" / "knowledge"


def fake_model(answer):
    client = Mock()

    client.responses.create.return_value = (
        SimpleNamespace(
            output_text=answer,
        )
    )

    return client


@pytest.fixture
def api_client():
    """Fresh test service; never call the real API."""

    mock_model = fake_model(
        "50级玩家可以参加周末挑战活动。[资料1]"
    )

    service = RagService.from_directory(
        KNOWLEDGE_DIR,
        client=mock_model,
    )

    app.dependency_overrides[get_rag_service] = (
        lambda: service
    )

    try:
        with TestClient(app) as http:
            yield http, mock_model
    finally:
        app.dependency_overrides.pop(
            get_rag_service,
            None,
        )


# 1. The RAG router is registered.
def test_rag_route_is_registered():
    paths = app.openapi()["paths"]

    assert "/rag/ask" in paths
    assert "post" in paths["/rag/ask"]


# 2. Original health endpoint remains available.
def test_health_api_is_preserved(api_client):
    http, _ = api_client

    response = http.get("/health")

    assert response.status_code == 200


# 3. Original player API remains available.
def test_player_api_is_preserved(api_client):
    http, _ = api_client

    response = http.get(
        "/servers/3/players"
    )

    assert response.status_code == 200

    players = response.json()

    assert len(players) == 3


# 4. RAG activity question succeeds via HTTP.
def test_rag_activity_answer(api_client):
    http, model = api_client

    response = http.post(
        "/rag/ask",
        json={
            "question": (
                "50级玩家可以参加什么活动？"
            ),
            "top_k": 3,
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == "answered"

    assert body["model_called"] is True
    assert body["retrieved_count"] == 1

    assert "周末挑战活动" in body["answer"]

    assert len(body["sources"]) == 1

    assert (
        body["sources"][0]["source"]
        == "活动规则.md"
    )

    assert (
        body["sources"][0]["heading"]
        == "周末挑战活动"
    )

    model.responses.create.assert_called_once()


# 5. Unrelated questions skip the model.
def test_rag_unrelated_question(api_client):
    http, model = api_client

    response = http.post(
        "/rag/ask",
        json={
            "question": (
                "火星基地的具体坐标是多少？"
            )
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == (
        "insufficient_evidence"
    )

    assert body["answer"] == INSUFFICIENT_ANSWER
    assert body["model_called"] is False
    assert body["sources"] == []

    model.responses.create.assert_not_called()


# 6. Whitespace-only questions are rejected.
def test_blank_question_returns_422(api_client):
    http, model = api_client

    response = http.post(
        "/rag/ask",
        json={
            "question": "   "
        },
    )

    assert response.status_code == 422

    model.responses.create.assert_not_called()


# 7. Invalid top_k values return HTTP 422.
@pytest.mark.parametrize(
    "top_k",
    [0, 6, -1, "3", 1.5, True],
)
def test_invalid_top_k_returns_422(
    api_client,
    top_k,
):
    http, model = api_client

    response = http.post(
        "/rag/ask",
        json={
            "question": "账号找回",
            "top_k": top_k,
        },
    )

    assert response.status_code == 422

    model.responses.create.assert_not_called()


# 8. Unexpected fields and wrong question types fail.
@pytest.mark.parametrize(
    "payload",
    [
        {
            "question": "账号找回",
            "admin": True,
        },
        {
            "question": 123,
        },
        {
            "top_k": 3,
        },
        {
            "question": "a" * 1001,
        },
    ],
)
def test_invalid_request_body(
    api_client,
    payload,
):
    http, model = api_client

    response = http.post(
        "/rag/ask",
        json=payload,
    )

    assert response.status_code == 422

    model.responses.create.assert_not_called()


# 9. Invalid model citations are rejected.
def test_bad_citation_is_rejected():
    client = fake_model(
        "50级可以参加周末挑战活动。[资料9]"
    )

    service = RagService.from_directory(
        KNOWLEDGE_DIR,
        client=client,
    )

    app.dependency_overrides[get_rag_service] = (
        lambda: service
    )

    try:
        with TestClient(app) as http:
            response = http.post(
                "/rag/ask",
                json={
                    "question": (
                        "50级玩家可以参加什么活动？"
                    )
                },
            )

        assert response.status_code == 200

        body = response.json()

        assert body["status"] == "rejected"
        assert body["sources"] == []
        assert body["issues"]

    finally:
        app.dependency_overrides.pop(
            get_rag_service,
            None,
        )


# 10. Service initialization is cached
# within the same process.
def test_rag_service_is_cached():
    get_rag_service.cache_clear()

    try:
        first = get_rag_service()
        second = get_rag_service()

        assert first is second

        assert len(
            first.retriever._indexed_chunks
        ) == 6

    finally:
        get_rag_service.cache_clear()