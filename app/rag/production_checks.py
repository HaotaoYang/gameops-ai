import json
import os
import re

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_KNOWLEDGE_DIR = (
    PROJECT_ROOT / "data" / "knowledge"
)


@dataclass(frozen=True)
class ReadinessReport:
    environment: str
    ready: bool
    issue_codes: tuple[str, ...]


def inspect_readiness(
    *,
    env: Mapping[str, str] | None = None,
    knowledge_dir: Path | None = None,
) -> ReadinessReport:
    """Inspect configuration without revealing secrets.

    This is a policy check, not a real LLM API probe.
    Production is deliberately blocked until the
    missing authorization architecture is implemented.
    """

    settings = os.environ if env is None else env

    environment = settings.get(
        "GAMEOPS_ENV",
        "development",
    )

    issues = []

    if environment not in {
        "development",
        "test",
        "production",
    }:
        issues.append("INVALID_ENVIRONMENT")
        environment = "unknown"

    model_mode = settings.get(
        "RAG_MODEL_MODE",
        "mock",
    )

    if model_mode not in {"mock", "real"}:
        issues.append("INVALID_MODEL_MODE")

    directory = (
        DEFAULT_KNOWLEDGE_DIR
        if knowledge_dir is None
        else Path(knowledge_dir)
    )

    if not directory.is_dir():
        issues.append("KNOWLEDGE_DIR_MISSING")
    else:
        # Check that at least one nonempty Markdown
        # file is available. Do not log its content.
        try:
            has_knowledge = any(
                path.is_file()
                and path.stat().st_size > 0
                for path in directory.rglob("*.md")
            )
        except OSError:
            has_knowledge = False

        if not has_knowledge:
            issues.append("KNOWLEDGE_FILES_MISSING")

    raw_tokens = settings.get(
        "RAG_CACHED_TOKENS_JSON",
        "{}",
    )

    try:
        token_mapping = json.loads(raw_tokens)
    except (TypeError, ValueError):
        token_mapping = None

    if (
        not isinstance(token_mapping, dict)
        or any(
            not isinstance(token, str)
            or len(token) < 16
            or not isinstance(scope, str)
            or not scope.strip()
            for token, scope in token_mapping.items()
        )
    ):
        issues.append("INVALID_TOKEN_MAPPING")

    revision = settings.get(
        "RAG_AUTHORIZATION_REVISION",
        "authz-v1",
    )

    if (
        not isinstance(revision, str)
        or re.fullmatch(
            r"[A-Za-z0-9._-]{1,64}",
            revision,
        ) is None
    ):
        issues.append("INVALID_AUTHORIZATION_REVISION")

    if model_mode == "real" and not settings.get(
        "OPENAI_API_KEY", ""
    ).strip():
        issues.append("MODEL_CREDENTIAL_MISSING")

    if environment == "production":
        if model_mode != "real":
            issues.append("PRODUCTION_MOCK_MODEL_FORBIDDEN")

        if not settings.get(
            "RAG_KNOWLEDGE_VERSION",
            "",
        ).strip():
            issues.append("KNOWLEDGE_VERSION_MISSING")

        if not settings.get(
            "RAG_GENERATION_PROFILE",
            "",
        ).strip():
            issues.append("GENERATION_PROFILE_MISSING")

        # These are known architectural blockers,
        # NOT environment-variable feature flags.
        issues.append("DOCUMENT_AUTHZ_NOT_IMPLEMENTED")
        issues.append("STATIC_TOKEN_AUTH_NOT_PRODUCTION_READY")

    return ReadinessReport(
        environment=environment,
        ready=not issues,
        issue_codes=tuple(sorted(set(issues))),
    )