import logging
import sys

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from app.main import app
from app.rag.api import get_rag_service
from app.rag.service import RagService
from app.rag.rag_agent import RagResult


ROOT = Path(__file__).resolve().parent


class ErrorService:
    def __init__(self, exc):
        self.exc = exc

    def ask(self, question, *, top_k=3):
        raise self.exc


class FailedService:
    def ask(self, question, *, top_k=3):
        return RagResult(
            status="failed",
            answer="internal secret",
            sources=(),
            retrieved_count=1,
            model_called=True,
            issues=("internal secret",),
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


def create_mock_rag_service():
    model = Mock()

    model.responses.create.return_value = (
        SimpleNamespace(
            output_text=(
                "50级玩家可以参加周末挑战活动。"
                "[资料1]"
            )
        )
    )

    return RagService.from_directory(
        ROOT / "data" / "knowledge",
        client=model,
    )


def run_case(name, service, question):
    with use_service(service) as client:
        response = client.post(
            "/rag/ask",
            json={
                "question": question,
                "top_k": 3,
            },
        )

        print(f"\n=== {name} ===")

        print(
            "HTTP状态：",
            response.status_code,
        )

        print(
            "Request ID：",
            response.headers.get(
                "X-Request-ID"
            ),
        )

        print(
            "响应耗时(ms)：",
            response.headers.get(
                "X-Response-Time-Ms"
            ),
        )

        body = response.json()

        print(
            "RAG状态：",
            body.get("status"),
        )

        if "code" in body:
            print(
                "错误代码：",
                body["code"],
            )

        if "retrieved_count" in body:
            print(
                "检索数量：",
                body["retrieved_count"],
            )

        if "model_called" in body:
            print(
                "模型调用：",
                body["model_called"],
            )


def main():
    logger = logging.getLogger(
        "app.rag.observability"
    )

    handler = logging.StreamHandler(
        sys.stdout
    )

    handler.setFormatter(
        logging.Formatter("%(message)s")
    )

    previous_level = logger.level
    previous_propagate = logger.propagate

    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    try:
        print("=== Day38 RAG请求追踪 ===")

        print("模式：离线Mock")
        print("不调用真实模型")

        normal = create_mock_rag_service()

        run_case(
            "正常回答",
            normal,
            "50级玩家可以参加什么活动？",
        )

        run_case(
            "资料不足",
            normal,
            "火星基地的具体坐标是多少？",
        )

        run_case(
            "模拟模型超时",
            ErrorService(
                TimeoutError(
                    "api_key=sk-example-secret"
                )
            ),
            "50级玩家可以参加什么活动？",
        )

        run_case(
            "旧RAG失败结果",
            FailedService(),
            "50级玩家可以参加什么活动？",
        )

        print("\n=== 演示结束 ===")
        print(
            "检查Request ID是否与日志中的"
            "request_id一致。"
        )

        print(
            "确认secret和用户问题原文"
            "没有进入结构化追踪日志。"
        )

    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate


if __name__ == "__main__":
    main()