from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class RagQuestionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    question: str = Field(
        min_length=1,
        max_length=1000,
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
    )

    @field_validator("question")
    @classmethod
    def normalize_question(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "问题不能为空"
            )

        return value


class RagSourceResponse(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    reference: str
    source: str
    heading: str
    chunk_id: str
    score: float


class RagAnswerResponse(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    status: Literal[
        "answered",
        "insufficient_evidence",
        "rejected",
        "failed",
    ]

    answer: str

    sources: list[RagSourceResponse]

    retrieved_count: int = Field(ge=0)

    model_called: bool

    issues: list[str]

class RagErrorResponse(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    status: Literal["failed"] = "failed"

    code: Literal[
        "MODEL_TIMEOUT",
        "MODEL_UNAVAILABLE",
        "MODEL_RATE_LIMITED",
        "SERVICE_UNAVAILABLE",
    ]

    message: str

    retryable: bool

class RagExecutionResponse(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    cache_hit: bool
    shared_flight: bool

    model_called_this_request: bool | None

    retrieved_count_this_request: (
        int | None
    ) = Field(default=None, ge=0)


class CachedRagAnswerResponse(RagAnswerResponse):
    execution: RagExecutionResponse