from pathlib import Path

from openai import OpenAI

from app.rag.documents import (
    load_documents,
)

from app.rag.section_chunker import (
    build_section_chunks,
)

from app.rag.weighted_retriever import (
    WeightedRetriever,
)

from app.rag.rag_agent import (
    RagResult,
    run_rag,
)


class RagService:
    """Reusable RAG application service."""

    def __init__(
        self,
        retriever: WeightedRetriever,
        *,
        client: OpenAI | None = None,
    ) -> None:
        self.retriever = retriever
        self.client = client

    @classmethod
    def from_directory(
        cls,
        directory: Path,
        *,
        client: OpenAI | None = None,
    ) -> "RagService":
        documents = load_documents(directory)

        chunks = build_section_chunks(
            documents
        )

        retriever = WeightedRetriever(chunks)

        return cls(
            retriever,
            client=client,
        )

    def ask(
        self,
        question: str,
        *,
        top_k: int = 3,
    ) -> RagResult:
        return run_rag(
            question,
            self.retriever,
            client=self.client,
            top_k=top_k,
        )