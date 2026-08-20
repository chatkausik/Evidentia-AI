"""Research endpoints (design doc §25, §27).

The route shapes and the SSE event vocabulary are defined here so the frontend can be
built against the real contract. The orchestrator behind them is M2/M3, so every endpoint
returns 501 rather than a plausible-looking fake: a stub that invents claims and citations
would be indistinguishable from the real thing in the UI, which is precisely the failure
mode this project exists to prevent.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from evidentia.api.deps import RuntimeDep
from evidentia.api.schemas import ResearchRequest

router = APIRouter(prefix="/v1/research", tags=["research"])

NOT_IMPLEMENTED = (
    "The research orchestrator arrives in M2 (LangGraph agents) and M3 (evidence "
    "intelligence). Retrieval is live now — use POST /v1/search or /v1/search/debug."
)

#: The §27 SSE event vocabulary, published so the frontend timeline can be built first.
EVENT_TYPES = [
    "research.started",
    "plan.created",
    "subquestion.started",
    "retrieval.completed",
    "evidence.discovered",
    "claim.generated",
    "verification.failed",
    "retrieval.retry",
    "synthesis.started",
    "research.completed",
]


@router.get("/events/types", tags=["research"])
async def event_types() -> dict[str, object]:
    """The SSE events a research run will emit (§27)."""
    return {"events": EVENT_TYPES, "implemented": False, "detail": NOT_IMPLEMENTED}


@router.post("", status_code=501)
async def start_research(runtime: RuntimeDep, request: ResearchRequest) -> None:
    raise HTTPException(status_code=501, detail=NOT_IMPLEMENTED)


@router.get("/{run_id}", status_code=501)
async def get_research(runtime: RuntimeDep, run_id: str) -> None:
    raise HTTPException(status_code=501, detail=NOT_IMPLEMENTED)


@router.get("/{run_id}/events", status_code=501)
async def research_events(runtime: RuntimeDep, run_id: str) -> None:
    raise HTTPException(status_code=501, detail=NOT_IMPLEMENTED)


@router.get("/{run_id}/evidence", status_code=501)
async def research_evidence(runtime: RuntimeDep, run_id: str) -> None:
    raise HTTPException(status_code=501, detail=NOT_IMPLEMENTED)
