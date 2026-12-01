from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv

from fastapi import (
    APIRouter,
    Depends,
)

from app.rag.service import RagService

from app.rag.api_schemas import (
    RagQuestionRequest,
    RagAnswerResponse,
    RagSourceResponse,
)


router = APIRouter(
    prefix="/rag",
    tags=["RAG"],
)


@lru_cache(maxsize=1)
def get_rag_service() -> RagService:
    """Initialize and reuse the local RAG service."""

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

    return RagService.from_directory(
        knowledge_dir
    )


@router.post(
    "/ask",
    response_model=RagAnswerResponse,
)
def ask_rag(
    request: RagQuestionRequest,
    service: RagService = Depends(
        get_rag_service
    ),
) -> RagAnswerResponse:

    result = service.ask(
        request.question,
        top_k=request.top_k,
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

    return RagAnswerResponse(
        status=result.status,
        answer=result.answer,
        sources=sources,
        retrieved_count=result.retrieved_count,
        model_called=result.model_called,
        issues=list(result.issues),
    )