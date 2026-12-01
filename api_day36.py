from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from app.main import app

from app.rag.api import get_rag_service

from app.rag.service import RagService


def main():
    project_root = Path(__file__).resolve().parent

    client_mock = Mock()

    client_mock.responses.create.return_value = (
        SimpleNamespace(
            output_text=(
                "50级玩家可以参加周末挑战活动。"
                "[资料1]"
            )
        )
    )

    rag_service = RagService.from_directory(
        project_root / "data" / "knowledge",
        client=client_mock,
    )

    # Replace the real service for this demo.
    app.dependency_overrides[get_rag_service] = (
        lambda: rag_service
    )

    try:
        with TestClient(app) as http:
            print("=== Day36 FastAPI RAG接口 ===")

            health = http.get("/health")

            print("\n健康检查")
            print("HTTP状态码：", health.status_code)
            print("返回内容：", health.json())

            response = http.post(
                "/rag/ask",
                json={
                    "question": "50级玩家可以参加什么活动？",
                    "top_k": 3,
                },
            )

            print("\n=== 正常问答 ===")
            print("HTTP状态码：", response.status_code)
            print("返回内容：", response.json())

            unrelated = http.post(
                "/rag/ask",
                json={
                    "question": "火星基地的具体坐标是多少？"
                },
            )

            print("\n=== 无资料拒答 ===")
            print("HTTP状态码：", unrelated.status_code)
            print("返回内容：", unrelated.json())

            invalid = http.post(
                "/rag/ask",
                json={
                    "question": "   ",
                    "top_k": 3,
                },
            )

            print("\n=== 请求参数验证 ===")
            print("HTTP状态码：", invalid.status_code)

            print(
                "验证错误数量：",
                len(invalid.json().get("detail", [])),
            )

            print("\n=== 模型调用次数 ===")

            print(
                client_mock.responses.create.call_count
            )

    finally:
        app.dependency_overrides.pop(
            get_rag_service,
            None,
        )


if __name__ == "__main__":
    main()