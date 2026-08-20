"""Evaluation results (design doc §25, §32).

Read-only for now: it serves what `evidentia eval` has already persisted into
`evaluation_results`. Triggering runs over HTTP arrives with the M4 evaluation platform.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from evidentia.api.deps import RuntimeDep
from evidentia.api.schemas import ExperimentListResponse, ExperimentMetrics

router = APIRouter(prefix="/v1/evals", tags=["evaluation"])


@router.get("/experiments", response_model=ExperimentListResponse)
async def experiments(
    runtime: RuntimeDep,
    suite: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ExperimentListResponse:
    """Every recorded evaluation run, newest first — the §32 dashboard's data source."""
    if suite is None:
        rows = await runtime.database.fetch_all(
            "SELECT eval_run_id, suite, experiment, metric, value, created_at"
            " FROM evaluation_results ORDER BY created_at DESC"
        )
    else:
        rows = await runtime.database.fetch_all(
            "SELECT eval_run_id, suite, experiment, metric, value, created_at"
            " FROM evaluation_results WHERE suite = ? ORDER BY created_at DESC",
            (suite,),
        )

    grouped: dict[str, ExperimentMetrics] = {}
    metrics: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        run_id = str(row["eval_run_id"])
        if run_id not in grouped:
            if len(grouped) >= limit:
                continue
            grouped[run_id] = ExperimentMetrics(
                experiment=str(row["experiment"] or "default"),
                eval_run_id=run_id,
                suite=str(row["suite"]),
                created_at=str(row["created_at"]) if row["created_at"] else None,
            )
        metrics[run_id][str(row["metric"])] = float(row["value"])

    for run_id, entry in grouped.items():
        entry.metrics = dict(sorted(metrics[run_id].items()))
    return ExperimentListResponse(experiments=list(grouped.values()))


@router.get("/{eval_run_id}", response_model=ExperimentMetrics)
async def evaluation_run(runtime: RuntimeDep, eval_run_id: str) -> ExperimentMetrics:
    rows = await runtime.database.fetch_all(
        "SELECT eval_run_id, suite, experiment, metric, value, created_at"
        " FROM evaluation_results WHERE eval_run_id = ?",
        (eval_run_id,),
    )
    if not rows:
        raise HTTPException(status_code=404, detail=f"no such evaluation run: {eval_run_id}")
    first = rows[0]
    return ExperimentMetrics(
        experiment=str(first["experiment"] or "default"),
        eval_run_id=eval_run_id,
        suite=str(first["suite"]),
        created_at=str(first["created_at"]) if first["created_at"] else None,
        metrics={str(row["metric"]): float(row["value"]) for row in rows},
    )
