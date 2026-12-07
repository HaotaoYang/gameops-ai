import logging

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from app.main import app

from app.rag.api import get_rag_service
from app.rag.service import RagService
from app.rag.rag_agent import RagResult

from app.rag.metrics import (
    parse_trace_line,
    summarize_rag_metrics,
)


ROOT = Path(__file__).resolve().parent


class TraceCaptureHandler(logging.Handler):
    """Collect structured trace messages in memory."""

    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(
            record.getMessage()
        )


class ErrorService:
    def __init__(self, exc):
        self.exc = exc

    def ask(self, question, *, top_k=3):
        raise self.exc


class FailedService:
    def ask(self, question, *, top_k=3):
        return RagResult(
            status="failed",
            answer="hidden internal error",
            sources=(),
            retrieved_count=1,
            model_called=True,
            issues=("hidden internal error",),
        )


def make_mock_rag(answer):
    mock = Mock()

    mock.responses.create.return_value = (
        SimpleNamespace(
            output_text=answer
        )
    )

    return RagService.from_directory(
        ROOT / "data" / "knowledge",
        client=mock,
    )


@contextmanager
def use_service(service):
    app.dependency_overrides[get_rag_service] = (
        lambda: service
    )

    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.pop(
            get_rag_service,
            None,
        )


def run_case(name, service, payload):
    with use_service(service) as client:
        response = client.post(
            "/rag/ask",
            json=payload,
        )

    print(
        f"{name}: HTTP {response.status_code}, "
        f"RAG={response.json().get('status')}"
    )

    return response


def format_rate(value):
    if value is None:
        return "N/A"

    return f"{value:.1%}"


def format_ms(value):
    if value is None:
        return "N/A"

    return f"{value:.3f} ms"


def print_latency(name, stats):
    print(f"\n{name}")

    print("样本数：", stats.count)
    print("平均耗时：", format_ms(stats.mean_ms))
    print("P50：", format_ms(stats.p50_ms))
    print("P95：", format_ms(stats.p95_ms))
    print("P99：", format_ms(stats.p99_ms))


def main():
    trace_logger = logging.getLogger(
        "app.rag.observability"
    )

    capture = TraceCaptureHandler()

    previous_level = trace_logger.level
    previous_propagate = trace_logger.propagate

    trace_logger.addHandler(capture)
    trace_logger.setLevel(logging.INFO)
    trace_logger.propagate = False

    try:
        print("=== Day39 RAG API指标统计 ===")
        print("模式：离线Mock")
        print("真实模型调用：无")

        answered = make_mock_rag(
            "50级玩家可以参加周末挑战活动。[资料1]"
        )

        rejected = make_mock_rag(
            "50级玩家可以参加周末挑战活动。[资料9]"
        )

        run_case(
            "正常回答",
            answered,
            {
                "question": (
                    "50级玩家可以参加什么活动？"
                )
            },
        )

        run_case(
            "资料不足",
            answered,
            {
                "question": (
                    "火星基地的具体坐标是多少？"
                )
            },
        )

        run_case(
            "引用不合法",
            rejected,
            {
                "question": (
                    "50级玩家可以参加什么活动？"
                )
            },
        )

        run_case(
            "参数校验失败",
            answered,
            {
                "question": "   "
            },
        )

        run_case(
            "模型超时",
            ErrorService(
                TimeoutError(
                    "secret upstream timeout"
                )
            ),
            {
                "question": (
                    "50级玩家可以参加什么活动？"
                )
            },
        )

        run_case(
            "旧RAG失败",
            FailedService(),
            {
                "question": (
                    "50级玩家可以参加什么活动？"
                )
            },
        )

        events = []

        for line in capture.messages:
            event = parse_trace_line(line)

            if event is not None:
                events.append(event)

        metrics = summarize_rag_metrics(events)

        print("\n=== HTTP指标 ===")

        print(
            "总请求数：",
            metrics.total_requests,
        )

        print(
            "HTTP成功：",
            metrics.http_success_count,
            format_rate(metrics.http_success_rate),
        )

        print(
            "客户端错误：",
            metrics.client_error_count,
            format_rate(metrics.client_error_rate),
        )

        print(
            "服务端错误：",
            metrics.server_error_count,
            format_rate(metrics.server_error_rate),
        )

        print("\n=== RAG业务状态分布 ===")

        for status, count in (
            metrics.rag_status_counts.items()
        ):
            print(status, count)

        print("\n=== 错误代码分布 ===")

        for code, count in (
            metrics.error_code_counts.items()
        ):
            print(code, count)

        print("\n=== 模型调用统计 ===")

        print(
            "确认调用：",
            metrics.model_called_true,
        )

        print(
            "确认未调用：",
            metrics.model_called_false,
        )

        print(
            "未知状态：",
            metrics.model_called_unknown,
        )

        print(
            "已知状态调用率：",
            format_rate(
                metrics.model_call_rate_known
            ),
        )

        print_latency(
            "全部请求延迟",
            metrics.latency_all,
        )

        print_latency(
            "HTTP 2xx请求延迟",
            metrics.latency_success,
        )

        print("\n=== 说明 ===")

        print(
            "这些指标来自6次离线Mock请求，"
            "不代表生产环境性能。"
        )

        print(
            "P50/P95/P99采用Nearest-Rank算法。"
        )

    finally:
        trace_logger.removeHandler(capture)

        trace_logger.setLevel(
            previous_level
        )

        trace_logger.propagate = (
            previous_propagate
        )


if __name__ == "__main__":
    main()