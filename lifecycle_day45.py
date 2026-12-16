import json
import secrets

from fastapi.testclient import TestClient

from app.safe_main import create_app

from app.rag.runtime_config import (
    StartupRejected,
)


QUESTION = "50级玩家可以参加什么活动？"


def main():
    token = secrets.token_urlsafe(32)

    settings = {
        "GAMEOPS_ENV": "development",

        "RAG_MODEL_MODE": "mock",

        "RAG_KNOWLEDGE_VERSION": "kb-v1",

        "RAG_GENERATION_PROFILE": (
            "day45-mock"
        ),

        "RAG_AUTHORIZATION_REVISION": (
            "authz-v1"
        ),

        "RAG_CACHED_TOKENS_JSON": (
            json.dumps({
                token: "tenant-a",
            })
        ),
    }

    application = create_app(
        env=settings
    )

    print("=== Day45 生命周期演示 ===")
    print("模式：离线Mock")
    print("真实模型API调用：0")

    print("\n=== 开发环境启动 ===")

    with TestClient(application) as http:
        live = http.get("/livez")
        ready = http.get("/readyz")

        print("livez：", live.status_code)
        print("readyz：", ready.status_code)
        print("就绪信息：", ready.json())

        runtime = application.state.runtime

        headers = {
            "Authorization": f"Bearer {token}",
        }

        payload = {
            "question": QUESTION,
            "top_k": 3,
        }

        first = http.post(
            "/rag/ask-cached",
            json=payload,
            headers=headers,
        )

        second = http.post(
            "/rag/ask-cached",
            json=payload,
            headers=headers,
        )

        print(
            "第一次请求HTTP：",
            first.status_code,
        )

        print(
            "第一次缓存命中：",
            first.headers.get("X-Cache-Hit"),
        )

        print(
            "第二次请求HTTP：",
            second.status_code,
        )

        print(
            "第二次缓存命中：",
            second.headers.get("X-Cache-Hit"),
        )

        assert live.status_code == 200
        assert ready.status_code == 200

        assert first.status_code == 200
        assert second.status_code == 200

        assert first.headers["X-Cache-Hit"] == "false"
        assert second.headers["X-Cache-Hit"] == "true"

        # Modify the external configuration after
        # startup. The running snapshot is unchanged.
        settings["RAG_MODEL_MODE"] = "real"

        settings["RAG_AUTHORIZATION_REVISION"] = (
            "authz-v2"
        )

        print("\n=== 配置冻结验证 ===")

        print(
            "外部模型模式：",
            settings["RAG_MODEL_MODE"],
        )

        print(
            "运行中模型模式：",
            runtime.config.model_mode,
        )

        print(
            "外部授权版本：",
            settings[
                "RAG_AUTHORIZATION_REVISION"
            ],
        )

        print(
            "运行中授权版本：",
            runtime.config.authorization_revision,
        )

        assert runtime.config.model_mode == "mock"

        assert (
            runtime.config.authorization_revision
            == "authz-v1"
        )

        assert (
            application.state.runtime
            is runtime
        )

    print("\n=== 服务关闭 ===")

    print(
        "运行资源已释放：",
        application.state.runtime is None,
    )

    print(
        "关闭后缓存条目：",
        runtime.cache.stats().entries,
    )

    assert application.state.runtime is None

    assert runtime.cache.stats().entries == 0

    print("\n=== 生产环境启动阻断 ===")

    blocked_app = create_app(
        env={
            **settings,

            "GAMEOPS_ENV": "production",

            "RAG_MODEL_MODE": "mock",
        }
    )

    blocked = False

    try:
        with TestClient(blocked_app):
            print("错误：生产环境不应该启动成功")

    except StartupRejected as exc:
        blocked = True

        print("生产启动已阻断")

        for code in exc.issue_codes:
            print(" -", code)

    assert blocked is True

    assert blocked_app.state.runtime is None

    print("\nDay45生命周期演示全部通过。")


if __name__ == "__main__":
    main()