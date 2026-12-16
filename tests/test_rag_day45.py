import json

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from fastapi.testclient import TestClient

from app import safe_main as safe

from app.rag.production_checks import (
    inspect_readiness,
)

from app.rag.runtime_config import (
    StartupRejected,
    load_runtime_config,
)


QUESTION = "50级玩家可以参加什么活动？"

TOKEN_A = "test-only-day45-token-a-123456"
TOKEN_B = "test-only-day45-token-b-123456"

FAKE_API_KEY = "sk-fake-day45-secret"


def settings(**overrides):
    result = {
        "GAMEOPS_ENV": "development",

        "RAG_MODEL_MODE": "mock",

        "RAG_KNOWLEDGE_VERSION": "kb-v1",

        "RAG_GENERATION_PROFILE": "profile-v1",

        "RAG_AUTHORIZATION_REVISION": "authz-v1",

        "RAG_CACHED_TOKENS_JSON": json.dumps({
            TOKEN_A: "tenant-a",
        }),
    }

    result.update(overrides)

    return result


class FakeClient:
    """Offline SDK-compatible client for tests."""

    def __init__(self):
        self.responses = self
        self.calls = 0
        self.close_calls = 0

    def create(self, **kwargs):
        self.calls += 1

        return SimpleNamespace(
            output_text=(
                "50级玩家可以参加周末挑战活动。"
                "[资料1]"
            )
        )

    def close(self):
        self.close_calls += 1


def ask_cached(
    http,
    *,
    token=TOKEN_A,
):
    return http.post(
        "/rag/ask-cached",
        headers={
            "Authorization": f"Bearer {token}",
        },
        json={
            "question": QUESTION,
            "top_k": 3,
        },
    )


# 1. The config is frozen and does not retain
# mutable token mappings or expose secrets in repr.
def test_day45_frozen_config():
    config = load_runtime_config(
        env=settings(
            RAG_MODEL_MODE="real",
            OPENAI_API_KEY=FAKE_API_KEY,
        ),
    )

    assert config.environment == "development"

    assert config.model_mode == "real"

    assert config.token_scopes == (
        (TOKEN_A, "tenant-a"),
    )

    with pytest.raises(FrozenInstanceError):
        config.model_mode = "mock"

    assert FAKE_API_KEY not in repr(config)
    assert TOKEN_A not in repr(config)


# 2. Invalid environment values must not
# be echoed in reports or startup errors.
def test_day45_invalid_environment_is_sanitized():
    secret = "unexpected-sensitive-env-value"

    env = settings(
        GAMEOPS_ENV=secret
    )

    report = inspect_readiness(
        env=env
    )

    assert report.ready is False

    assert report.environment == "unknown"

    assert (
        "INVALID_ENVIRONMENT"
        in report.issue_codes
    )

    assert secret not in repr(report)

    with pytest.raises(
        StartupRejected
    ) as exc:
        load_runtime_config(env=env)

    assert secret not in str(exc.value)


# 3. Production must be rejected BEFORE
# the model client factory is called.
def test_day45_production_startup_blocked():
    calls = []

    def factory(config):
        calls.append(config)

        return FakeClient()

    application = safe.create_app(
        env=settings(
            GAMEOPS_ENV="production",
            RAG_MODEL_MODE="real",
            OPENAI_API_KEY=FAKE_API_KEY,
        ),

        client_factory=factory,
    )

    with pytest.raises(
        StartupRejected
    ) as exc:
        with TestClient(application):
            pytest.fail(
                "Production must not start"
            )

    assert (
        "DOCUMENT_AUTHZ_NOT_IMPLEMENTED"
        in exc.value.issue_codes
    )

    assert (
        "STATIC_TOKEN_AUTH_NOT_PRODUCTION_READY"
        in exc.value.issue_codes
    )

    assert calls == []

    assert application.state.runtime is None


# 4. Explicit mock mode cannot accidentally
# create a real OpenAI SDK client.
def test_day45_mock_ignores_real_credential(
    monkeypatch,
):
    def forbidden_openai(**kwargs):
        pytest.fail(
            "Mock mode created a real SDK client"
        )

    monkeypatch.setattr(
        safe,
        "OpenAI",
        forbidden_openai,
    )

    application = safe.create_app(
        env=settings(
            RAG_MODEL_MODE="mock",
            OPENAI_API_KEY=FAKE_API_KEY,
        ),
    )

    with TestClient(application) as http:
        runtime = application.state.runtime

        assert runtime.config.model_mode == "mock"
        assert runtime.config.api_key == ""

        response = http.post(
            "/rag/ask",
            json={
                "question": QUESTION,
                "top_k": 3,
            },
        )

        assert response.status_code == 200

        assert response.json()["model_called"] is True


# 5. Liveness and readiness are different.
# TestClient without a context does not run lifespan.
def test_day45_readiness_lifecycle():
    application = safe.create_app(
        env=settings()
    )

    http = TestClient(application)

    try:
        live = http.get("/livez")
        ready = http.get("/readyz")

        business = http.post(
            "/rag/ask",
            json={
                "question": QUESTION,
            },
        )

        assert live.status_code == 200
        assert ready.status_code == 503

        assert business.status_code == 503

        assert "RUNTIME_NOT_READY" in (
            ready.json()["issue_codes"]
        )

    finally:
        http.close()

    with TestClient(application) as http:
        ready = http.get("/readyz")

        assert ready.status_code == 200

        assert ready.json()["status"] == "ready"

        assert ready.headers["cache-control"] == (
            "no-store"
        )

    assert application.state.runtime is None


# 6. Both HTTP endpoints reuse the same
# startup-owned RagService and model client.
def test_day45_runtime_resources_reused():
    client = FakeClient()

    factory_calls = []

    def factory(config):
        factory_calls.append(config)

        return client

    application = safe.create_app(
        env=settings(),
        client_factory=factory,
    )

    with TestClient(application) as http:
        runtime = application.state.runtime

        original = http.post(
            "/rag/ask",
            json={
                "question": QUESTION,
                "top_k": 3,
            },
        )

        first = ask_cached(http)
        second = ask_cached(http)

        assert original.status_code == 200
        assert first.status_code == 200
        assert second.status_code == 200

        assert first.headers[
            "X-Cache-Hit"
        ] == "false"

        assert second.headers[
            "X-Cache-Hit"
        ] == "true"

        assert (
            application.state.runtime
            is runtime
        )

        # One uncached request plus the first
        # cached endpoint request.
        assert client.calls == 2

        assert len(factory_calls) == 1

    assert client.close_calls == 1


# 7. Changes outside the frozen config
# do not change the running authorization state.
def test_day45_config_snapshot_is_stable():
    env = settings()

    client = FakeClient()

    application = safe.create_app(
        env=env,

        client_factory=lambda config: client,
    )

    with TestClient(application) as http:
        first = ask_cached(http)

        assert first.status_code == 200

        # Change the external settings.
        env["RAG_MODEL_MODE"] = "real"

        env["RAG_AUTHORIZATION_REVISION"] = (
            "authz-v2"
        )

        env["RAG_CACHED_TOKENS_JSON"] = (
            json.dumps({
                TOKEN_B: "tenant-a",
            })
        )

        old_token = ask_cached(
            http,
            token=TOKEN_A,
        )

        new_token = ask_cached(
            http,
            token=TOKEN_B,
        )

        runtime = application.state.runtime

        assert runtime.config.model_mode == "mock"

        assert (
            runtime.config.authorization_revision
            == "authz-v1"
        )

        # This documents the deliberate limitation:
        # authorization changes require a restart.
        assert old_token.status_code == 200

        assert old_token.headers[
            "X-Cache-Hit"
        ] == "true"

        assert new_token.status_code == 401

        assert client.calls == 1


# 8. If resource initialization fails after
# client creation, close the partial resource.
def test_day45_partial_initialization_cleanup(
    monkeypatch,
):
    client = FakeClient()

    def broken_knowledge(*args, **kwargs):
        raise RuntimeError(
            "secret internal knowledge path"
        )

    monkeypatch.setattr(
        safe.RagService,
        "from_directory",
        broken_knowledge,
    )

    application = safe.create_app(
        env=settings(),

        client_factory=lambda config: client,
    )

    with pytest.raises(
        StartupRejected
    ) as exc:
        with TestClient(application):
            pytest.fail(
                "Broken initialization was accepted"
            )

    assert exc.value.issue_codes == (
        "RESOURCE_INITIALIZATION_FAILED",
    )

    assert (
        "secret internal knowledge path"
        not in str(exc.value)
    )

    assert client.close_calls == 1

    assert application.state.runtime is None


# 9. Shutdown clears the cache and closes
# the client owned by this lifespan.
def test_day45_shutdown_cleanup():
    client = FakeClient()

    application = safe.create_app(
        env=settings(),

        client_factory=lambda config: client,
    )

    with TestClient(application) as http:
        response = ask_cached(http)

        assert response.status_code == 200

        runtime = application.state.runtime

        assert runtime.cache.stats().entries == 1

        assert client.close_calls == 0

    assert application.state.runtime is None

    assert runtime.cache.stats().entries == 0

    assert client.close_calls == 1


# 10. Real mode requires credentials and
# selects the correct factory without real I/O.
def test_day45_real_mode_factory_selection(
    monkeypatch,
):
    client = FakeClient()

    sdk_calls = []

    def fake_openai(**kwargs):
        sdk_calls.append(kwargs)

        return client

    monkeypatch.setattr(
        safe,
        "OpenAI",
        fake_openai,
    )

    missing = safe.create_app(
        env=settings(
            RAG_MODEL_MODE="real",
        ),
    )

    with pytest.raises(
        StartupRejected
    ) as exc:
        with TestClient(missing):
            pytest.fail(
                "Missing credential was accepted"
            )

    assert (
        "MODEL_CREDENTIAL_MISSING"
        in exc.value.issue_codes
    )

    assert sdk_calls == []

    configured = safe.create_app(
        env=settings(
            RAG_MODEL_MODE="real",
            OPENAI_API_KEY=FAKE_API_KEY,
        ),
    )

    with TestClient(configured) as http:
        ready = http.get("/readyz")

        assert ready.status_code == 200

        assert ready.json()["model_mode"] == "real"

        assert len(sdk_calls) == 1

        assert sdk_calls[0]["api_key"] == (
            FAKE_API_KEY
        )

        # Initializing a client does not mean
        # an external model was called.
        assert client.calls == 0

    assert client.close_calls == 1