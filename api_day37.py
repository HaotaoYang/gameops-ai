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

class FailingService:
    def __init__(self, error):
        self.error = error

    def ask(self, question, *, top_k=3):
        raise self.error

class FailedResultService:
    def ask(self, question, *, top_k=3):
        return RagResult(
            status="failed",
            answer="internal secret details",
            sources=(),
            retrieved_count=1,
            model_called=True,
            issues=("internal secret details",),
        )

@contextmanager
def client_with_service(service):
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

def run_case(name, service):
    with client_with_service(service) as http:
        response = http.post(
            "/rag/ask",
            json={
                "question": (
                    "50级玩家可以参加什么活动？"
                ),
                "top_k": 3,
            },
        )

        print(f"\n=== {name} ===")
        print("HTTP：", response.status_code)
        print("响应：", response.json())

        if "retry-after" in response.headers:
            print(
                "Retry-After：",
                response.headers["retry-after"],
            )

def main():
    mock_model = Mock()

    mock_model.responses.create.return_value = (
        SimpleNamespace(
            output_text=(
                "50级玩家可以参加周末挑战活动。[资料1]"
            )
        )
    )

    normal_service = RagService.from_directory(
        ROOT / "data" / "knowledge",
        client=mock_model,
    )

    print("=== Day37 RAG API故障处理 ===")
    print("演示模式：Mock，不调用真实模型")

    run_case(
        "正常回答",
        normal_service,
    )

    run_case(
        "模型超时",
        FailingService(
            TimeoutError("secret internal timeout")
        ),
    )

    run_case(
        "模型连接失败",
        FailingService(
            ConnectionError(
                "secret internal host"
            )
        ),
    )

    run_case(
        "未知内部异常",
        FailingService(
            RuntimeError(
                "api_key=sk-example-secret"
            )
        ),
    )

    run_case(
        "Day31已捕获的失败状态",
        FailedResultService(),
    )

    print("\n=== 演示完成 ===")
    print(
        "检查异常中的secret字符串"
        "是否未出现在HTTP响应中。"
    )


if __name__ == "__main__":
    main()