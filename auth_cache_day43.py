import os
import secrets

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from app.main import app

from app.rag.cache_auth import (
    get_token_scopes,
)

from app.rag.cached_api import (
    get_singleflight_service,
)

from app.rag.service import RagService

from app.rag.answer_cache import (
    TTLAnswerCache,
)

from app.rag.singleflight import (
    SingleFlightCachedRagService,
)


ROOT = Path(__file__).resolve().parent

QUESTION = "50级玩家可以参加什么活动？"


def show(label, response, model):
    print(f"\n=== {label} ===")

    print("HTTP：", response.status_code)

    print(
        "缓存命中：",
        response.headers.get("X-Cache-Hit"),
    )

    print(
        "共享Flight：",
        response.headers.get("X-Shared-Flight"),
    )

    print(
        "HTTP禁止缓存：",
        response.headers.get("Cache-Control"),
    )

    print(
        "Request ID：",
        response.headers.get("X-Request-ID"),
    )

    body = response.json()

    print("业务状态：", body.get("status"))

    if "execution" in body:
        print(
            "本次模型调用：",
            body["execution"][
                "model_called_this_request"
            ],
        )

        print(
            "本次检索数量：",
            body["execution"][
                "retrieved_count_this_request"
            ],
        )

    print(
        "累计Mock模型调用：",
        model.responses.create.call_count,
    )


def main():
    token_a = secrets.token_urlsafe(32)
    token_b = secrets.token_urlsafe(32)

    authorized_tokens = {
        token_a: "tenant-a",
        token_b: "tenant-b",
    }

    original_revision = os.environ.get(
        "RAG_AUTHORIZATION_REVISION"
    )

    os.environ[
        "RAG_AUTHORIZATION_REVISION"
    ] = "authz-v1"

    model = Mock()

    model.responses.create.return_value = (
        SimpleNamespace(
            output_text=(
                "50级玩家可以参加周末挑战活动。"
                "[资料1]"
            )
        )
    )

    service = RagService.from_directory(
        ROOT / "data" / "knowledge",
        client=model,
    )

    wrapper = SingleFlightCachedRagService(
        service,
        TTLAnswerCache(
            ttl_seconds=60,
            max_entries=100,
        ),
        knowledge_version="kb-v1",
        generation_profile="day43-mock",
    )

    app.dependency_overrides[
        get_token_scopes
    ] = lambda: authorized_tokens

    app.dependency_overrides[
        get_singleflight_service
    ] = lambda: wrapper

    payload = {
        "question": QUESTION,
        "top_k": 3,
    }

    headers_a = {
        "Authorization": f"Bearer {token_a}"
    }

    headers_b = {
        "Authorization": f"Bearer {token_b}"
    }

    try:
        print("=== Day43 权限变更与缓存演示 ===")
        print("离线Mock，不调用真实模型")
        print("演示令牌不会打印")

        with TestClient(app) as http:
            first = http.post(
                "/rag/ask-cached",
                json=payload,
                headers=headers_a,
            )

            show(
                "Tenant A首次请求",
                first,
                model,
            )

            second = http.post(
                "/rag/ask-cached",
                json=payload,
                headers=headers_a,
            )

            show(
                "Tenant A再次请求",
                second,
                model,
            )

            os.environ[
                "RAG_AUTHORIZATION_REVISION"
            ] = "authz-v2"

            third = http.post(
                "/rag/ask-cached",
                json=payload,
                headers=headers_a,
            )

            show(
                "权限版本更新为authz-v2",
                third,
                model,
            )

            # Revoke tenant A's credential.
            authorized_tokens.pop(token_a)

            fourth = http.post(
                "/rag/ask-cached",
                json=payload,
                headers=headers_a,
            )

            show(
                "Tenant A令牌已撤销",
                fourth,
                model,
            )

            fifth = http.post(
                "/rag/ask-cached",
                json=payload,
                headers=headers_b,
            )

            show(
                "Tenant B独立请求",
                fifth,
                model,
            )

        assert [
            first.status_code,
            second.status_code,
            third.status_code,
            fourth.status_code,
            fifth.status_code,
        ] == [200, 200, 200, 401, 200]

        assert (
            first.json()["execution"]["cache_hit"]
            is False
        )

        assert (
            second.json()["execution"]["cache_hit"]
            is True
        )

        assert (
            second.json()["execution"][
                "model_called_this_request"
            ] is False
        )

        assert (
            third.json()["execution"]["cache_hit"]
            is False
        )

        assert (
            fifth.json()["execution"]["cache_hit"]
            is False
        )

        assert model.responses.create.call_count == 3

        assert all(
            response.headers.get("cache-control")
            == "private, no-store"
            for response in [
                first,
                second,
                third,
                fourth,
                fifth,
            ]
        )

        print("\n=== 最终验证 ===")
        print("权限版本隔离：通过")
        print("令牌撤销：通过")
        print("当前请求执行状态：通过")
        print("错误响应禁止HTTP缓存：通过")
        print("Mock模型调用总次数：3")
        print("\nDay43演示通过。")

    finally:
        app.dependency_overrides.pop(
            get_token_scopes,
            None,
        )

        app.dependency_overrides.pop(
            get_singleflight_service,
            None,
        )

        if original_revision is None:
            os.environ.pop(
                "RAG_AUTHORIZATION_REVISION",
                None,
            )
        else:
            os.environ[
                "RAG_AUTHORIZATION_REVISION"
            ] = original_revision


if __name__ == "__main__":
    main()