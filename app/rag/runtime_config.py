import json
import os

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from app.rag.production_checks import (
    DEFAULT_KNOWLEDGE_DIR,
    inspect_readiness,
)


class StartupRejected(RuntimeError):
    """A safe startup error containing only issue codes."""

    def __init__(
        self,
        issue_codes: tuple[str, ...],
    ):
        self.issue_codes = issue_codes

        super().__init__(
            "STARTUP_REJECTED: "
            + ", ".join(issue_codes)
        )


@dataclass(frozen=True)
class RuntimeConfig:
    environment: str

    model_mode: str

    knowledge_dir: Path = field(repr=False)

    knowledge_version: str

    generation_profile: str

    authorization_revision: str

    token_scopes: tuple[
        tuple[str, str], ...
    ] = field(repr=False)

    api_key: str = field(repr=False)

    cache_ttl_seconds: float = 60.0

    cache_max_entries: int = 100


def load_runtime_config(
    *,
    env: Mapping[str, str] | None = None,
    knowledge_dir: Path | None = None,
) -> RuntimeConfig:
    """Read and validate one configuration snapshot."""

    # Copy the environment rather than keeping
    # a reference to the mutable os.environ object.
    settings = dict(
        os.environ if env is None else env
    )

    directory = (
        DEFAULT_KNOWLEDGE_DIR
        if knowledge_dir is None
        else Path(knowledge_dir)
    )

    report = inspect_readiness(
        env=settings,
        knowledge_dir=directory,
    )

    if not report.ready:
        raise StartupRejected(
            report.issue_codes
        )

    model_mode = settings.get(
        "RAG_MODEL_MODE",
        "mock",
    )

    knowledge_version = settings.get(
        "RAG_KNOWLEDGE_VERSION",
        "development-kb-v1",
    ).strip()

    generation_profile = settings.get(
        "RAG_GENERATION_PROFILE",
        "development-profile-v1",
    ).strip()

    issues = []

    if not knowledge_version:
        issues.append(
            "KNOWLEDGE_VERSION_MISSING"
        )

    if not generation_profile:
        issues.append(
            "GENERATION_PROFILE_MISSING"
        )

    if issues:
        raise StartupRejected(
            tuple(sorted(issues))
        )

    token_mapping = json.loads(
        settings.get(
            "RAG_CACHED_TOKENS_JSON",
            "{}",
        )
    )

    # Do not retain the real model credential
    # in a runtime configured for mock mode.
    api_key = (
        settings.get(
            "OPENAI_API_KEY",
            "",
        ).strip()
        if model_mode == "real"
        else ""
    )

    return RuntimeConfig(
        environment=report.environment,

        model_mode=model_mode,

        knowledge_dir=directory,

        knowledge_version=knowledge_version,

        generation_profile=generation_profile,

        authorization_revision=settings.get(
            "RAG_AUTHORIZATION_REVISION",
            "authz-v1",
        ),

        token_scopes=tuple(
            sorted(token_mapping.items())
        ),

        api_key=api_key,
    )