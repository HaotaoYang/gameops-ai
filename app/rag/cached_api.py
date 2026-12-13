import os
import json

from functools import lru_cache

from fastapi import (
    APIRouter,
    Depends,
    Request,
    Response,
)

from app.rag.api import get_rag_service

from app.rag.api_schemas import (
    RagQuestionRequest,
    CachedRagAnswerResponse,
    RagExecutionResponse,
    RagSourceResponse,
    RagErrorResponse,
)

from app.rag.answer_cache import TTLAnswerCache
from app.rag.singleflight import (
    SingleFlightCachedRagService,
)

from app.rag.cache_auth import (
    CachePrincipal,
    get_cache_principal,
)

from app.rag.error_handling import (
    classify_exception,
    handle_rag_exception,
    handle_legacy_failed_result,
)


router = APIRouter(
    prefix="/rag",
    tags=["RAG Cache"],
)


@lru_cache(maxsize=1)
def get_singleflight_service():

    cache = TTLAnswerCache(
        ttl_seconds=60,
        max_entries=100,
    )

    knowledge_version = os.getenv(
        "RAG_KNOWLEDGE_VERSION",
        "day42-kb-manual-v1",
    )

    generation_profile = os.getenv(
        "RAG_GENERATION_PROFILE",
        "day42-rag-generation-v1",
    )

    return SingleFlightCachedRagService(
        get_rag_service(),
        cache,
        knowledge_version=knowledge_version,
        generation_profile=generation_profile,
    )

def make_trusted_cache_scope(
    principal: CachePrincipal,
) -> str:
    """Encode authorization context without ambiguity."""

    return json.dumps(
        {
            "scope": principal.scope,
            "authorization_revision": (
                principal.authorization_revision
            ),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

@router.post(
    "/ask-cached",
    response_model=CachedRagAnswerResponse,
    responses={
        401: {
            "description": "未通过服务端认证",
        },
        503: {
            "model": RagErrorResponse,
            "description": "RAG服务暂时不可用",
        },
        504: {
            "model": RagErrorResponse,
            "description": "模型响应超时",
        },
    },
)
def ask_cached_rag(
    request: RagQuestionRequest,
    http_request: Request,
    response: Response,
    principal: CachePrincipal = Depends(
        get_cache_principal
    ),
    service: SingleFlightCachedRagService = Depends(
        get_singleflight_service
    ),
):
    try:
        trusted_scope = make_trusted_cache_scope(
            principal
        )

        outcome = service.ask(
            request.question,
            top_k=request.top_k,
            scope=trusted_scope,
            cacheable=True,
        )

        result = outcome.answer.result

        cache_hit = outcome.answer.cache_hit
        shared_flight = outcome.shared_flight

        model_called_now = (
            outcome.answer.model_called_this_request
        )

        retrieved_now = (
            outcome.answer.retrieved_count_this_request
        )

        # These reflect the CURRENT HTTP request.
        http_request.state.rag_status = (
            result.status
        )

        http_request.state.retrieved_count = (
            retrieved_now
        )

        http_request.state.model_called = (
            model_called_now
        )

        http_request.state.cache_hit = cache_hit
        http_request.state.shared_flight = (
            shared_flight
        )

        if result.status == "failed":
            http_request.state.error_code = (
                "SERVICE_UNAVAILABLE"
            )

            return handle_legacy_failed_result()

        # Keep browser/proxy caches from storing
        # potentially scoped RAG responses.
        response.headers["Cache-Control"] = (
            "private, no-store"
        )

        response.headers["X-Cache-Hit"] = (
            "true" if cache_hit else "false"
        )

        response.headers["X-Shared-Flight"] = (
            "true" if shared_flight else "false"
        )

        sources = [
            RagSourceResponse(
                reference=source.reference,
                source=source.source,
                heading=source.heading,
                chunk_id=source.chunk_id,
                score=source.score,
            )
            for source in result.sources
        ]

        return CachedRagAnswerResponse(
            status=result.status,
            answer=result.answer,
            sources=sources,
            retrieved_count=result.retrieved_count,
            model_called=result.model_called,
            issues=list(result.issues),
            execution=RagExecutionResponse(
                cache_hit=cache_hit,
                shared_flight=shared_flight,
                model_called_this_request=(
                    model_called_now
                ),
                retrieved_count_this_request=(
                    retrieved_now
                ),
            ),
        )

    except Exception as exc:
        spec = classify_exception(exc)

        http_request.state.rag_status = "failed"
        http_request.state.error_code = spec.code

        http_request.state.model_called = None
        http_request.state.retrieved_count = None
        http_request.state.cache_hit = None
        http_request.state.shared_flight = None

        return handle_rag_exception(exc)