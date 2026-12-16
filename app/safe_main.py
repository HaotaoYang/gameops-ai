import hmac
import logging

from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace

from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Request,
)

from fastapi.responses import JSONResponse

from fastapi.security import (
    HTTPAuthorizationCredentials,
)

from openai import OpenAI

from app.rag.api import (
    router as rag_router,
    get_rag_service,
)

from app.rag.cached_api import (
    router as cached_rag_router,
    get_singleflight_service,
)

from app.rag.cache_auth import (
    CachePrincipal,
    bearer_scheme,
    get_cache_principal,
)

from app.rag.service import RagService

from app.rag.answer_cache import (
    TTLAnswerCache,
)

from app.rag.singleflight import (
    SingleFlightCachedRagService,
)

from app.rag.observability import (
    RagObservabilityMiddleware,
)

from app.rag.runtime_config import (
    RuntimeConfig,
    StartupRejected,
    load_runtime_config,
)


logger = logging.getLogger(
    "app.safe_main"
)


class OfflineMockClient:
    """Explicit local mock. Never performs network I/O."""

    def __init__(self):
        self.responses = self

    def create(self, **kwargs):
        return SimpleNamespace(
            output_text=(
                "这是离线模拟回答，"
                "仅用于接口测试。[资料1]"
            )
        )

    def close(self):
        pass


def build_model_client(
    config: RuntimeConfig,
):
    if config.model_mode == "mock":
        return OfflineMockClient()

    if config.model_mode == "real":
        return OpenAI(
            api_key=config.api_key,
            timeout=10,
            max_retries=0,
        )

    raise StartupRejected(
        ("INVALID_MODEL_MODE",)
    )


@dataclass(frozen=True)
class RuntimeResources:
    config: RuntimeConfig

    rag: RagService

    cache: TTLAnswerCache

    cached_rag: SingleFlightCachedRagService


def require_runtime(
    request: Request,
) -> RuntimeResources:
    runtime = getattr(
        request.app.state,
        "runtime",
        None,
    )

    if runtime is None:
        request.state.rag_status = "failed"

        request.state.error_code = (
            "RUNTIME_NOT_READY"
        )

        raise HTTPException(
            status_code=503,
            detail="运行资源尚未就绪",
        )

    return runtime


def runtime_rag_service(
    runtime: RuntimeResources = Depends(
        require_runtime
    ),
):
    return runtime.rag


def runtime_cached_service(
    runtime: RuntimeResources = Depends(
        require_runtime
    ),
):
    return runtime.cached_rag


def frozen_cache_principal(
    credentials: (
        HTTPAuthorizationCredentials | None
    ) = Depends(bearer_scheme),

    runtime: RuntimeResources = Depends(
        require_runtime
    ),
) -> CachePrincipal:

    matched_scope = None

    if credentials is not None:
        supplied = (
            credentials.credentials
            .encode("utf-8")
        )

        for token, scope in (
            runtime.config.token_scopes
        ):
            if hmac.compare_digest(
                supplied,
                token.encode("utf-8"),
            ):
                matched_scope = scope

    if matched_scope is None:
        raise HTTPException(
            status_code=401,
            detail="未认证的请求",
            headers={
                "WWW-Authenticate": "Bearer",
            },
        )

    return CachePrincipal(
        scope=matched_scope,

        authorization_revision=(
            runtime.config
            .authorization_revision
        ),
    )


def create_app(
    *,
    env=None,
    knowledge_dir=None,
    client_factory=None,
):
    """Create a RAG application with owned resources.

    Explicit client_factory injection is for tests.
    Production policy is checked before invoking it.
    """

    @asynccontextmanager
    async def lifespan(application):
        application.state.runtime = None

        # Fail before creating any model resources.
        config = load_runtime_config(
            env=env,
            knowledge_dir=knowledge_dir,
        )

        factory = (
            build_model_client
            if client_factory is None
            else client_factory
        )

        client = None
        cache = None

        try:
            try:
                client = factory(config)

                rag = RagService.from_directory(
                    config.knowledge_dir,
                    client=client,
                )

                cache = TTLAnswerCache(
                    ttl_seconds=(
                        config.cache_ttl_seconds
                    ),

                    max_entries=(
                        config.cache_max_entries
                    ),
                )

                cached_rag = (
                    SingleFlightCachedRagService(
                        rag,
                        cache,

                        knowledge_version=(
                            config.knowledge_version
                        ),

                        generation_profile=(
                            config.generation_profile
                        ),
                    )
                )

                application.state.runtime = (
                    RuntimeResources(
                        config=config,
                        rag=rag,
                        cache=cache,
                        cached_rag=cached_rag,
                    )
                )

            except Exception:
                # Do not leak raw initialization
                # exceptions, credentials or paths.
                raise StartupRejected(
                    (
                        "RESOURCE_INITIALIZATION_FAILED",
                    )
                ) from None

            logger.info(
                "runtime_started"
            )

            # Startup completes here.
            yield

        finally:
            # Both normal shutdown and partial
            # initialization failure reach here.
            application.state.runtime = None

            try:
                if cache is not None:
                    cache.clear()

            finally:
                if client is not None:
                    try:
                        client.close()
                    except Exception:
                        logger.warning(
                            "MODEL_CLIENT_CLOSE_FAILED"
                        )

            logger.info(
                "runtime_stopped"
            )

    application = FastAPI(
        title="GameOps AI Safe Runtime",
        lifespan=lifespan,
    )

    application.state.runtime = None

    application.include_router(
        rag_router
    )

    application.include_router(
        cached_rag_router
    )

    application.add_middleware(
        RagObservabilityMiddleware
    )

    # Reuse existing HTTP routers while replacing
    # their environment-based lazy dependencies.
    application.dependency_overrides[
        get_rag_service
    ] = runtime_rag_service

    application.dependency_overrides[
        get_singleflight_service
    ] = runtime_cached_service

    application.dependency_overrides[
        get_cache_principal
    ] = frozen_cache_principal

    @application.get("/livez")
    def liveness():
        return JSONResponse(
            status_code=200,
            content={
                "status": "alive",
            },
            headers={
                "Cache-Control": "no-store",
            },
        )

    @application.get("/readyz")
    def readiness():
        runtime = (
            application.state.runtime
        )

        if runtime is None:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "issue_codes": [
                        "RUNTIME_NOT_READY"
                    ],
                },
                headers={
                    "Cache-Control": "no-store",
                },
            )

        return JSONResponse(
            status_code=200,
            content={
                "status": "ready",

                "environment": (
                    runtime.config.environment
                ),

                "model_mode": (
                    runtime.config.model_mode
                ),

                "issue_codes": [],
            },
            headers={
                "Cache-Control": "no-store",
            },
        )

    return application


app = create_app()