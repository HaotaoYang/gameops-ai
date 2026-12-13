import json
import logging
import os
import secrets

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from app.main import app
from app.rag.api import get_rag_service
from app.rag.cached_api import get_singleflight_service

from app.rag.service import RagService
from app.rag.answer_cache import TTLAnswerCache
from app.rag.singleflight import (
    SingleFlightCachedRagService,
)

from app.rag.metrics import (
    parse_trace_line,
    summarize_rag_metrics,
)


ROOT = Path(__file__).resolve().parent

QUESTION = "50级玩家可以参加什么活动？"


class CollectingHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(
            record.getMessage()
        )


def print_result(label, response, model):
    print(f"\n=== {label} ===")

    print("HTTP：", response.status_code)

    print(
        "X-Cache-Hit：",
        response.headers.get("X-Cache-Hit"),
    )

    print(
        "X-Shared-Flight：",
        response.headers.get("X-Shared-Flight"),
    )

    print(
        "Request ID：",
        response.headers.get("X-Request-ID"),
    )

    print(
        "RAG状态：",
        response.json().get("status"),
    )

    print(
        "累计Mock模型调用次数：",
        model.responses.create.call_count,
    )


def main():
    token_a = secrets.token_urlsafe(32)
    token_b = secrets.token_urlsafe(32)

    # Preserve any user environment setting.
    old_mapping = os.environ.get(
        "RAG_CACHED_TOKENS_JSON"
    )

    os.environ["RAG_CACHED_TOKENS_JSON"] = (
        json.dumps({
            token_a: "tenant-a",
            token_b: "tenant-b",
        })
    )

    model = Mock()

    model.responses.create.return_value = (
        SimpleNamespace(
            output_text=(
                "50级玩家可以参加周末挑战活动。"
                "[资料1]"
            )
        )
    )

    rag_service = RagService.from_directory(
        ROOT / "data" / "knowledge",
        client=model,
    )

    cache = TTLAnswerCache(
        ttl_seconds=60,
        max_entries=100,
    )

    wrapper = SingleFlightCachedRagService(
        rag_service,
        cache,
        knowledge_version="kb-v1",
        generation_profile="day42-mock",
    )

    app.dependency_overrides[
        get_singleflight_service
    ] = lambda: wrapper

    # Explicitly override any previously cached
    # real RAG dependencies only for this demo.
    app.dependency_overrides[
        get_rag_service
    ] = lambda: rag_service

    trace_logger = logging.getLogger(
        "app.rag.observability"
    )

    collector = CollectingHandler()

    old_level = trace_logger.level
    old_propagate = trace_logger.propagate

    trace_logger.addHandler(collector)
    trace_logger.setLevel(logging.INFO)
    trace_logger.propagate = False

    try:
        print("=== Day42 安全缓存HTTP接口 ===")
        print("模式：离线Mock")
        print("演示令牌：仅内存使用，不打印")

        with TestClient(app) as http:
            payload = {
                "question": QUESTION,
                "top_k": 3,
            }

            headers_a = {
                "Authorization": (
                    f"Bearer {token_a}"
                )
            }

            headers_b = {
                "Authorization": (
                    f"Bearer {token_b}"
                )
            }

            first = http.post(
                "/rag/ask-cached",
                json=payload,
                headers=headers_a,
            )

            print_result(
                "Tenant A首次请求",
                first,
                model,
            )

            second = http.post(
                "/rag/ask-cached",
                json=payload,
                headers=headers_a,
            )

            print_result(
                "Tenant A重复请求",
                second,
                model,
            )

            third = http.post(
                "/rag/ask-cached",
                json=payload,
                headers=headers_b,
            )

            print_result(
                "Tenant B相同问题",
                third,
                model,
            )

            unauthorized = http.post(
                "/rag/ask-cached",
                json=payload,
            )

            print_result(
                "没有Bearer令牌",
                unauthorized,
                model,
            )

        events = []

        for line in collector.messages:
            event = parse_trace_line(line)

            if event is not None:
                events.append(event)

        metrics = summarize_rag_metrics(events)

        print("\n=== 追踪指标 ===")

        print("请求数：", metrics.total_requests)

        print(
            "缓存命中：",
            metrics.cache_hit_count,
        )

        print(
            "共享Flight：",
            metrics.shared_flight_count,
        )

        print(
            "完整缓存观测次数：",
            metrics.cache_observed_count,
        )

        print(
            "Mock模型调用总数：",
            model.responses.create.call_count,
        )

        assert first.status_code == 200
        assert second.status_code == 200
        assert third.status_code == 200
        assert unauthorized.status_code == 401

        assert first.headers["X-Cache-Hit"] == "false"
        assert second.headers["X-Cache-Hit"] == "true"
        assert third.headers["X-Cache-Hit"] == "false"

        assert model.responses.create.call_count == 2

        assert metrics.total_requests == 4
        assert metrics.cache_hit_count == 1
        assert metrics.shared_flight_count == 0
        assert metrics.cache_observed_count == 3

        assert all(
            response.headers.get("X-Request-ID")
            for response in [
                first,
                second,
                third,
                unauthorized,
            ]
        )

        print("\nDay42 HTTP缓存演示通过。")

    finally:
        trace_logger.removeHandler(collector)
        trace_logger.setLevel(old_level)
        trace_logger.propagate = old_propagate

        app.dependency_overrides.pop(
            get_singleflight_service,
            None,
        )

        app.dependency_overrides.pop(
            get_rag_service,
            None,
        )

        if old_mapping is None:
            os.environ.pop(
                "RAG_CACHED_TOKENS_JSON",
                None,
            )
        else:
            os.environ[
                "RAG_CACHED_TOKENS_JSON"
            ] = old_mapping


if __name__ == "__main__":
    main()