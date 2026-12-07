import json
import logging
import uuid

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.rag.api import get_rag_service
from app.rag.service import RagService

from app.rag.metrics import (
    parse_trace_line,
    percentile_nearest_rank,
    calculate_latency,
    summarize_rag_metrics,
)


ROOT = Path(__file__).resolve().parents[1]


def make_event(
    *,
    http_status=200,
    rag_status="answered",
    retrieved_count=1,
    model_called=True,
    error_code=None,
    duration_ms=10.0,
):
    return {
        "event": "rag_request",
        "request_id": uuid.uuid4().hex,
        "method": "POST",
        "route": "/rag/ask",
        "http_status": http_status,
        "rag_status": rag_status,
        "retrieved_count": retrieved_count,
        "model_called": model_called,
        "error_code": error_code,
        "duration_ms": duration_ms,
    }


# 1. A valid Day38 log line can be parsed.
def test_day39_parse_valid_trace():
    event = make_event()

    line = (
        "rag_request "
        + json.dumps(event)
    )

    parsed = parse_trace_line(line)

    assert parsed == event

    assert parse_trace_line(
        "INFO unrelated startup message"
    ) is None


# 2. Invalid JSON and unexpected fields
# must not silently enter the metric system.
def test_day39_reject_malformed_logs():
    with pytest.raises(ValueError):
        parse_trace_line(
            "rag_request {invalid-json"
        )

    event = make_event()

    event["question"] = (
        "secret private question"
    )

    with pytest.raises(
        ValueError,
        match="字段",
    ):
        parse_trace_line(
            "rag_request "
            + json.dumps(event)
        )


# 3. Reject invalid IDs, duration values
# and malformed model call metadata.
def test_day39_reject_bad_event_values():
    wrong_id = make_event()

    wrong_id["request_id"] = (
        "not-a-valid-uuid"
    )

    invalid_duration = make_event()

    invalid_duration["duration_ms"] = -1

    invalid_model_flag = make_event()

    invalid_model_flag["model_called"] = (
        "unknown"
    )

    invalid_count = make_event()

    invalid_count["retrieved_count"] = -2

    for event in [
        wrong_id,
        invalid_duration,
        invalid_model_flag,
        invalid_count,
    ]:
        with pytest.raises(ValueError):
            summarize_rag_metrics([event])


# 4. Empty metrics use None instead of
# misleading zero percentages.
def test_day39_empty_metrics():
    result = summarize_rag_metrics([])

    assert result.total_requests == 0

    assert result.http_success_rate is None
    assert result.client_error_rate is None
    assert result.server_error_rate is None

    assert result.model_call_rate_known is None

    assert result.latency_all.count == 0
    assert result.latency_all.p95_ms is None


# 5. HTTP success and failure ratios
# must use all requests as denominator.
def test_day39_http_rates():
    events = [
        make_event(http_status=200),
        make_event(http_status=200),
        make_event(
            http_status=422,
            rag_status="validation_error",
        ),
        make_event(
            http_status=503,
            rag_status="failed",
            error_code="SERVICE_UNAVAILABLE",
        ),
        make_event(
            http_status=504,
            rag_status="failed",
            error_code="MODEL_TIMEOUT",
        ),
    ]

    metrics = summarize_rag_metrics(events)

    assert metrics.total_requests == 5

    assert metrics.http_success_count == 2
    assert metrics.client_error_count == 1
    assert metrics.server_error_count == 2

    assert metrics.http_success_rate == (
        pytest.approx(0.4)
    )

    assert metrics.client_error_rate == (
        pytest.approx(0.2)
    )

    assert metrics.server_error_rate == (
        pytest.approx(0.4)
    )


# 6. RAG status and error codes
# are counted independently.
def test_day39_error_distribution():
    events = [
        make_event(),
        make_event(
            rag_status="insufficient_evidence",
            retrieved_count=0,
            model_called=False,
        ),
        make_event(
            http_status=503,
            rag_status="failed",
            error_code="MODEL_UNAVAILABLE",
        ),
        make_event(
            http_status=503,
            rag_status="failed",
            error_code="MODEL_UNAVAILABLE",
        ),
        make_event(
            http_status=504,
            rag_status="failed",
            error_code="MODEL_TIMEOUT",
        ),
    ]

    metrics = summarize_rag_metrics(events)

    assert metrics.rag_status_counts == {
        "answered": 1,
        "failed": 3,
        "insufficient_evidence": 1,
    }

    assert metrics.error_code_counts == {
        "MODEL_TIMEOUT": 1,
        "MODEL_UNAVAILABLE": 2,
    }


# 7. Unknown model states are excluded
# from the known-state call-rate denominator.
def test_day39_model_call_rate():
    events = [
        make_event(model_called=True),
        make_event(model_called=True),
        make_event(model_called=False),
        make_event(model_called=None),
        make_event(model_called=None),
    ]

    metrics = summarize_rag_metrics(events)

    assert metrics.model_called_true == 2
    assert metrics.model_called_false == 1
    assert metrics.model_called_unknown == 2

    assert metrics.model_call_rate_known == (
        pytest.approx(2 / 3)
    )


# 8. Nearest-rank percentiles must match
# their precisely defined positions.
def test_day39_latency_percentiles():
    durations = list(range(1, 21))

    assert percentile_nearest_rank(
        durations, 50
    ) == 10.0

    assert percentile_nearest_rank(
        durations, 95
    ) == 19.0

    assert percentile_nearest_rank(
        durations, 99
    ) == 20.0

    stats = calculate_latency(durations)

    assert stats.count == 20
    assert stats.mean_ms == 10.5
    assert stats.p50_ms == 10.0
    assert stats.p95_ms == 19.0
    assert stats.p99_ms == 20.0


# 9. Successful requests get a separate
# latency distribution; duplicates fail.
def test_day39_success_latency_and_duplicates():
    events = [
        make_event(
            http_status=200,
            duration_ms=10,
        ),
        make_event(
            http_status=200,
            duration_ms=20,
        ),
        make_event(
            http_status=200,
            duration_ms=30,
        ),
        make_event(
            http_status=503,
            rag_status="failed",
            error_code="SERVICE_UNAVAILABLE",
            duration_ms=100,
        ),
        make_event(
            http_status=504,
            rag_status="failed",
            error_code="MODEL_TIMEOUT",
            duration_ms=200,
        ),
    ]

    metrics = summarize_rag_metrics(events)

    assert metrics.latency_all.count == 5
    assert metrics.latency_all.p95_ms == 200.0

    assert metrics.latency_success.count == 3
    assert metrics.latency_success.p50_ms == 20.0
    assert metrics.latency_success.p95_ms == 30.0

    duplicate = make_event()

    with pytest.raises(
        ValueError,
        match="重复",
    ):
        summarize_rag_metrics([
            duplicate,
            duplicate,
        ])


# 10. Integration with the real Day38
# ASGI middleware and FastAPI application.
def test_day39_actual_http_trace_integration(
    caplog,
):
    caplog.set_level(
        logging.INFO,
        logger="app.rag.observability",
    )

    mock_model = Mock()

    mock_model.responses.create.return_value = (
        SimpleNamespace(
            output_text=(
                "50级玩家可以参加周末挑战活动。[资料1]"
            )
        )
    )

    service = RagService.from_directory(
        ROOT / "data" / "knowledge",
        client=mock_model,
    )

    app.dependency_overrides[get_rag_service] = (
        lambda: service
    )

    try:
        with TestClient(app) as http:
            answered = http.post(
                "/rag/ask",
                json={
                    "question": (
                        "50级玩家可以参加什么活动？"
                    )
                },
            )

            invalid = http.post(
                "/rag/ask",
                json={
                    "question": "   "
                },
            )

        assert answered.status_code == 200
        assert invalid.status_code == 422

    finally:
        app.dependency_overrides.pop(
            get_rag_service,
            None,
        )

    events = []

    for record in caplog.records:
        if record.name != "app.rag.observability":
            continue

        parsed = parse_trace_line(
            record.getMessage()
        )

        if parsed is not None:
            events.append(parsed)

    assert len(events) == 2

    metrics = summarize_rag_metrics(events)

    assert metrics.total_requests == 2
    assert metrics.http_success_count == 1
    assert metrics.client_error_count == 1

    assert metrics.http_success_rate == 0.5

    assert metrics.rag_status_counts == {
        "answered": 1,
        "validation_error": 1,
    }

    assert metrics.model_called_true == 1
    assert metrics.model_called_unknown == 1

    assert (
        events[0]["request_id"]
        == answered.headers["X-Request-ID"]
    )

    assert (
        events[1]["request_id"]
        == invalid.headers["X-Request-ID"]
    )

    assert metrics.latency_all.p95_ms is not None