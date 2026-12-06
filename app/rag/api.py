import os

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

from fastapi import (
    APIRouter,
    Depends,
)

from openai import OpenAI

from app.rag.service import RagService

from app.rag.api_schemas import (
    RagQuestionRequest,
    RagAnswerResponse,
    RagSourceResponse,
    RagErrorResponse,
)

from app.rag.error_handling import (
    handle_rag_exception,
    handle_legacy_failed_result,
)

router = APIRouter(
    prefix="/rag",
    tags=["RAG"],
)


@lru_cache(maxsize=1)
def get_rag_service() -> RagService:
    """Build and cache the keyword-based RAG service."""

    project_root = (
        Path(__file__)
        .resolve()
        .parents[2]
    )

    load_dotenv(project_root / ".env")

    knowledge_dir = (
        project_root
        / "data"
        / "knowledge"
    )

    model_client = None

    # Build an explicitly configured SDK client
    # only when credentials are available.
    if os.getenv("OPENAI_API_KEY"):
        model_client = OpenAI(
            timeout=10.0,
            max_retries=0,
        )

    return RagService.from_directory(
        knowledge_dir,
        client=model_client
    )


@router.post(
    "/ask",
    response_model=RagAnswerResponse,
    responses={
        503: {
            "model": RagErrorResponse,
            "description": (
                "模型或RAG服务暂时不可用"
            ),
        },
        504: {
            "model": RagErrorResponse,
            "description": (
                "模型请求超时"
            ),
        },
    },
)
def ask_rag(
    request: RagQuestionRequest,
    service: RagService = Depends(
        get_rag_service
    ),
):
    try:
        result = service.ask(
            request.question,
            top_k=request.top_k,
        )

        if result.status == "failed":
            return handle_legacy_failed_result()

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

        return RagAnswerResponse(
            status=result.status,
            answer=result.answer,
            sources=sources,
            retrieved_count=result.retrieved_count,
            model_called=result.model_called,
            issues=list(result.issues),
        )

    except Exception as exc:
        return handle_rag_exception(exc)