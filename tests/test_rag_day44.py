import json

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

from app.rag.production_checks import (
    inspect_readiness,
)


def make_knowledge(tmp_path):
    directory = tmp_path / "knowledge"

    directory.mkdir()

    (directory / "rules.md").write_text(
        "# 活动规则\n50级可以参加周末挑战。",
        encoding="utf-8",
    )

    return directory


def settings(**overrides):
    data = {
        "GAMEOPS_ENV": "development",
        "RAG_MODEL_MODE": "mock",
        "RAG_CACHED_TOKENS_JSON": "{}",
        "RAG_AUTHORIZATION_REVISION": "authz-v1",
    }

    data.update(overrides)

    return data


# 1. Development may pass the configured
# local checks with a valid knowledge file.
def test_day44_development_ready(tmp_path):
    directory = make_knowledge(tmp_path)

    report = inspect_readiness(
        env=settings(),
        knowledge_dir=directory,
    )

    assert report.ready is True
    assert report.environment == "development"
    assert report.issue_codes == ()


# 2. Missing knowledge directory must fail.
def test_day44_missing_knowledge_directory(
    tmp_path,
):
    report = inspect_readiness(
        env=settings(),
        knowledge_dir=tmp_path / "missing",
    )

    assert report.ready is False

    assert "KNOWLEDGE_DIR_MISSING" in (
        report.issue_codes
    )


# 3. An empty knowledge directory must fail.
def test_day44_empty_knowledge_directory(
    tmp_path,
):
    directory = tmp_path / "empty"
    directory.mkdir()

    report = inspect_readiness(
        env=settings(),
        knowledge_dir=directory,
    )

    assert report.ready is False

    assert "KNOWLEDGE_FILES_MISSING" in (
        report.issue_codes
    )


# 4. Invalid runtime mode is rejected.
def test_day44_invalid_environment_and_mode(
    tmp_path,
):
    directory = make_knowledge(tmp_path)

    report = inspect_readiness(
        env=settings(
            GAMEOPS_ENV="unknown",
            RAG_MODEL_MODE="unsupported",
        ),
        knowledge_dir=directory,
    )

    assert report.ready is False

    assert "INVALID_ENVIRONMENT" in (
        report.issue_codes
    )

    assert "INVALID_MODEL_MODE" in (
        report.issue_codes
    )


# 5. Broken authentication and revision
# configuration must not pass readiness.
def test_day44_invalid_auth_configuration(
    tmp_path,
):
    directory = make_knowledge(tmp_path)

    report = inspect_readiness(
        env=settings(
            RAG_CACHED_TOKENS_JSON="{bad-json",
            RAG_AUTHORIZATION_REVISION=(
                "invalid revision"
            ),
        ),
        knowledge_dir=directory,
    )

    assert report.ready is False

    assert "INVALID_TOKEN_MAPPING" in (
        report.issue_codes
    )

    assert "INVALID_AUTHORIZATION_REVISION" in (
        report.issue_codes
    )


# 6. A real model mode requires credentials,
# but the actual credential must not be exposed.
def test_day44_real_model_credentials(
    tmp_path,
):
    directory = make_knowledge(tmp_path)

    missing = inspect_readiness(
        env=settings(
            RAG_MODEL_MODE="real",
        ),
        knowledge_dir=directory,
    )

    assert "MODEL_CREDENTIAL_MISSING" in (
        missing.issue_codes
    )

    provided = inspect_readiness(
        env=settings(
            RAG_MODEL_MODE="real",
            OPENAI_API_KEY="sk-fake-secret-day44",
        ),
        knowledge_dir=directory,
    )

    assert (
        "MODEL_CREDENTIAL_MISSING"
        not in provided.issue_codes
    )

    assert "sk-fake-secret-day44" not in str(
        provided
    )


# 7. Production is blocked even with
# plausible-looking configuration.
def test_day44_production_fails_closed(
    tmp_path,
):
    directory = make_knowledge(tmp_path)

    report = inspect_readiness(
        env=settings(
            GAMEOPS_ENV="production",
            RAG_MODEL_MODE="real",
            OPENAI_API_KEY="sk-fake-secret-day44",
            RAG_KNOWLEDGE_VERSION="kb-v1",
            RAG_GENERATION_PROFILE="profile-v1",
            RAG_CACHED_TOKENS_JSON=json.dumps({
                "test-only-token-123456":
                    "tenant-a",
            }),
        ),
        knowledge_dir=directory,
    )

    assert report.ready is False

    assert (
        "DOCUMENT_AUTHZ_NOT_IMPLEMENTED"
        in report.issue_codes
    )

    assert (
        "STATIC_TOKEN_AUTH_NOT_PRODUCTION_READY"
        in report.issue_codes
    )


# 8. Readiness output never contains
# configuration secrets or raw tokens.
def test_day44_report_does_not_leak_secrets(
    tmp_path,
):
    directory = make_knowledge(tmp_path)

    secret = "sk-sensitive-value-example"
    token = "test-sensitive-token-123456"

    report = inspect_readiness(
        env=settings(
            GAMEOPS_ENV="production",
            RAG_MODEL_MODE="real",
            OPENAI_API_KEY=secret,
            RAG_CACHED_TOKENS_JSON=json.dumps({
                token: "tenant-a",
            }),
        ),
        knowledge_dir=directory,
    )

    output = repr(report)

    assert secret not in output
    assert token not in output
    assert "tenant-a" not in output


# 9. Live and ready HTTP endpoints
# behave differently when readiness fails.
def test_day44_livez_and_readyz(
    monkeypatch,
):
    monkeypatch.setenv(
        "GAMEOPS_ENV",
        "production",
    )

    with TestClient(app) as http:
        live = http.get("/livez")
        ready = http.get("/readyz")

    assert live.status_code == 200
    assert live.json() == {
        "status": "alive",
    }

    assert ready.status_code == 503
    assert ready.json()["status"] == (
        "not_ready"
    )

    assert "DOCUMENT_AUTHZ_NOT_IMPLEMENTED" in (
        ready.json()["issue_codes"]
    )

    assert live.headers["cache-control"] == (
        "no-store"
    )

    assert ready.headers["cache-control"] == (
        "no-store"
    )


# 10. Existing HTTP routes and API schema
# remain available after registration.
def test_day44_existing_api_compatibility():
    with TestClient(app) as http:
        health = http.get("/health")

        players = http.get(
            "/servers/1/players"
        )

        openapi = http.get("/openapi.json")

    assert health.status_code == 200
    assert players.status_code == 200
    assert openapi.status_code == 200

    paths = openapi.json()["paths"]

    assert "/rag/ask" in paths
    assert "/rag/ask-cached" in paths

    assert "/livez" in paths
    assert "/readyz" in paths