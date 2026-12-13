from fastapi import APIRouter, Response
from fastapi.responses import JSONResponse

from app.rag.production_checks import (
    inspect_readiness,
)


router = APIRouter(
    tags=["Service Health"],
)


@router.get("/livez")
def liveness():
    """Shallow liveness: the process can respond."""

    return JSONResponse(
        status_code=200,
        content={
            "status": "alive",
        },
        headers={
            "Cache-Control": "no-store",
        },
    )


@router.get("/readyz")
def readiness():
    """Return 503 when the configured policy fails."""

    report = inspect_readiness()

    status_code = 200 if report.ready else 503

    return JSONResponse(
        status_code=status_code,
        content={
            "status": (
                "ready"
                if report.ready
                else "not_ready"
            ),
            "environment": report.environment,
            "issue_codes": list(report.issue_codes),
        },
        headers={
            "Cache-Control": "no-store",
        },
    )