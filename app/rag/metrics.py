import json
import math
import re
import uuid

from collections import Counter
from dataclasses import dataclass
from collections.abc import Iterable


TRACE_PREFIX = "rag_request "

TRACE_FIELDS = frozenset({
    "event",
    "request_id",
    "method",
    "route",
    "http_status",
    "rag_status",
    "retrieved_count",
    "model_called",
    "error_code",
    "duration_ms",
})

CACHE_TRACE_FIELDS = frozenset({
    "cache_hit",
    "shared_flight",
})

RAG_STATUSES = frozenset({
    "answered",
    "auth_error",
    "insufficient_evidence",
    "rejected",
    "failed",
    "validation_error",
    "unhandled_error",
})


@dataclass(frozen=True)
class LatencyStats:
    count: int
    mean_ms: float | None
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


@dataclass(frozen=True)
class RagMetrics:
    total_requests: int

    http_success_count: int
    client_error_count: int
    server_error_count: int

    http_success_rate: float | None
    client_error_rate: float | None
    server_error_rate: float | None

    rag_status_counts: dict[str, int]
    error_code_counts: dict[str, int]

    model_called_true: int
    model_called_false: int
    model_called_unknown: int
    model_call_rate_known: float | None

    latency_all: LatencyStats
    latency_success: LatencyStats

    cache_hit_count: int
    shared_flight_count: int
    cache_observed_count: int


def validate_trace_event(event: dict) -> dict:
    """Validate Day38's fixed, safe log schema."""

    if not isinstance(event, dict):
        raise ValueError("追踪事件必须是对象")

    fields = set(event)

    legacy_fields = TRACE_FIELDS

    cached_fields = (
        TRACE_FIELDS | CACHE_TRACE_FIELDS
    )

    if fields == legacy_fields:
        if event["route"] != "/rag/ask":
            raise ValueError(
                "旧日志协议仅适用于原RAG端点"
            )

    elif fields == cached_fields:
        if event["route"] != "/rag/ask-cached":
            raise ValueError(
                "缓存日志接口路径不合法"
            )

        for name in CACHE_TRACE_FIELDS:
            value = event[name]

            if (
                value is not None
                and type(value) is not bool
            ):
                raise ValueError(
                    "缓存状态字段类型不合法"
                )

    else:
        raise ValueError(
            "追踪事件字段与协议不一致"
        )

    if event["event"] != "rag_request":
        raise ValueError("事件类型不合法")

    request_id = event["request_id"]

    if (
        not isinstance(request_id, str)
        or len(request_id) != 32
    ):
        raise ValueError("Request ID不合法")

    try:
        parsed_id = uuid.UUID(hex=request_id)
    except (ValueError, AttributeError) as exc:
        raise ValueError(
            "Request ID不合法"
        ) from exc

    if parsed_id.version != 4:
        raise ValueError(
            "Request ID必须是UUID4"
        )

    if event["method"] != "POST":
        raise ValueError("HTTP方法不合法")

    if event["route"] not in {
        "/rag/ask",
        "/rag/ask-cached",
    }:
        raise ValueError("接口路径不合法")

    status = event["http_status"]

    if (
        type(status) is not int
        or not 200 <= status <= 599
    ):
        raise ValueError("HTTP状态码不合法")

    if event["rag_status"] not in RAG_STATUSES:
        raise ValueError("RAG状态不合法")

    retrieved = event["retrieved_count"]

    if retrieved is not None and (
        type(retrieved) is not int
        or retrieved < 0
    ):
        raise ValueError("检索数量不合法")

    if (
        event["model_called"] is not None
        and type(event["model_called"]) is not bool
    ):
        raise ValueError("模型调用状态不合法")

    error_code = event["error_code"]

    if error_code is not None and (
        not isinstance(error_code, str)
        or re.fullmatch(
            r"[A-Z][A-Z0-9_]*",
            error_code,
        ) is None
    ):
        raise ValueError("错误代码不合法")

    duration = event["duration_ms"]

    if (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or not math.isfinite(duration)
        or duration < 0
    ):
        raise ValueError("请求耗时不合法")

    return {
        **event,
        "duration_ms": float(duration),
    }


def parse_trace_line(line: str) -> dict | None:
    """Parse one Day38 structured log message.

    Returns None for unrelated log lines.
    Raises ValueError for malformed RAG trace lines.
    """

    if not line.startswith(TRACE_PREFIX):
        return None

    try:
        payload = json.loads(
            line[len(TRACE_PREFIX):]
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            "RAG追踪日志JSON格式错误"
        ) from exc

    return validate_trace_event(payload)


def percentile_nearest_rank(
    values: Iterable[float],
    percentile: int,
) -> float | None:
    """Nearest-rank percentile, no interpolation."""

    if not 0 < percentile <= 100:
        raise ValueError(
            "百分位必须在0到100之间"
        )

    ordered = sorted(values)

    if not ordered:
        return None

    if any(
        not math.isfinite(value) or value < 0
        for value in ordered
    ):
        raise ValueError("耗时数据不合法")

    rank = max(
        1,
        math.ceil(
            len(ordered) * percentile / 100
        ),
    )

    return float(
        ordered[rank - 1]
    )


def calculate_latency(
    durations: Iterable[float],
) -> LatencyStats:
    values = list(durations)

    if not values:
        return LatencyStats(
            count=0,
            mean_ms=None,
            p50_ms=None,
            p95_ms=None,
            p99_ms=None,
        )

    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
        for value in values
    ):
        raise ValueError("请求耗时数据不合法")

    return LatencyStats(
        count=len(values),
        mean_ms=round(
            math.fsum(values) / len(values),
            3,
        ),
        p50_ms=percentile_nearest_rank(
            values, 50
        ),
        p95_ms=percentile_nearest_rank(
            values, 95
        ),
        p99_ms=percentile_nearest_rank(
            values, 99
        ),
    )


def safe_rate(
    numerator: int,
    denominator: int,
) -> float | None:
    if denominator == 0:
        return None

    return numerator / denominator


def summarize_rag_metrics(
    events: Iterable[dict],
) -> RagMetrics:
    """Aggregate a batch of Day38 trace events."""

    records = []
    seen_request_ids = set()

    for raw_event in events:
        event = validate_trace_event(raw_event)

        request_id = event["request_id"]

        if request_id in seen_request_ids:
            raise ValueError(
                "出现重复的Request ID"
            )

        seen_request_ids.add(request_id)
        records.append(event)

    total = len(records)

    http_success = sum(
        200 <= item["http_status"] < 300
        for item in records
    )

    client_errors = sum(
        400 <= item["http_status"] < 500
        for item in records
    )

    server_errors = sum(
        500 <= item["http_status"] < 600
        for item in records
    )

    rag_status_counts = dict(
        sorted(
            Counter(
                item["rag_status"]
                for item in records
            ).items()
        )
    )

    error_code_counts = dict(
        sorted(
            Counter(
                item["error_code"]
                for item in records
                if item["error_code"] is not None
            ).items()
        )
    )

    called_true = sum(
        item["model_called"] is True
        for item in records
    )

    called_false = sum(
        item["model_called"] is False
        for item in records
    )

    called_unknown = sum(
        item["model_called"] is None
        for item in records
    )

    durations_all = [
        item["duration_ms"]
        for item in records
    ]

    durations_success = [
        item["duration_ms"]
        for item in records
        if 200 <= item["http_status"] < 300
    ]

    cache_records = [
        item
        for item in records
        if item["route"] == "/rag/ask-cached"
    ]

    cache_hit_count = sum(
        item["cache_hit"] is True
        for item in cache_records
    )

    shared_flight_count = sum(
        item["shared_flight"] is True
        for item in cache_records
    )

    cache_observed_count = sum(
        item["cache_hit"] is not None
        and item["shared_flight"] is not None
        for item in cache_records
    )

    return RagMetrics(
        total_requests=total,

        http_success_count=http_success,
        client_error_count=client_errors,
        server_error_count=server_errors,

        http_success_rate=safe_rate(
            http_success, total
        ),
        client_error_rate=safe_rate(
            client_errors, total
        ),
        server_error_rate=safe_rate(
            server_errors, total
        ),

        rag_status_counts=rag_status_counts,
        error_code_counts=error_code_counts,

        model_called_true=called_true,
        model_called_false=called_false,
        model_called_unknown=called_unknown,

        model_call_rate_known=safe_rate(
            called_true,
            called_true + called_false,
        ),

        latency_all=calculate_latency(
            durations_all
        ),
        latency_success=calculate_latency(
            durations_success
        ),
        cache_hit_count=cache_hit_count,
        shared_flight_count=shared_flight_count,
        cache_observed_count=cache_observed_count,
    )