"""FastAPI application (design doc §25).

Deferred to Phase 5 and deliberately absent here: authentication, per-tenant
authorization, and rate limiting. `namespace` is threaded through every endpoint so those
become additive rather than a refactor — but until then this server trusts its caller and
must not be exposed publicly.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from evidentia import __version__
from evidentia.api.deps import lifespan
from evidentia.api.routers import documents, evals, research, search, system

DESCRIPTION = """
Autonomous Research & Evidence Intelligence Platform.

**Live now:** document intake, hybrid retrieval (dense + BM25 -> RRF -> rerank) with the
full rank trace, corpus browsing, and evaluation results.

**Not yet implemented:** the research orchestrator (`/v1/research`) arrives with M2/M3.
Those endpoints return 501 rather than synthetic data.
"""


def create_app() -> FastAPI:
    app = FastAPI(
        title="Evidentia AI",
        description=DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
    )

    # Dev-only: the Next.js dev server runs on a different origin. Phase 5 replaces this
    # with a real origin allowlist alongside authentication.
    # 3100, not 3000: port 3000 is a crowded default and was already taken on this machine
    # by an unrelated project, which silently served *its* UI at localhost:3000 instead.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3100",
            "http://127.0.0.1:3100",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(system.router)
    app.include_router(documents.router)
    app.include_router(search.router)
    app.include_router(evals.router)
    app.include_router(research.router)
    return app


app = create_app()
