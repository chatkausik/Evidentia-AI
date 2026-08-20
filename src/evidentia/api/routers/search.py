"""Search endpoints (design doc §25, §31).

`/v1/search/debug` returns the full §11 audit trail, which is what backs the Research
Studio's retrieval debugger.
"""

from __future__ import annotations

from fastapi import APIRouter

from evidentia.api.deps import RuntimeDep
from evidentia.api.schemas import SearchRequest, SearchResponse

router = APIRouter(prefix="/v1/search", tags=["search"])


async def _run(runtime: RuntimeDep, request: SearchRequest, *, debug: bool) -> SearchResponse:
    result = await runtime.retriever.search(
        request.query,
        namespace=request.namespace or runtime.settings.default_namespace,
        top_k=request.top_k,
        metadata_filter=request.metadata_filter,
        use_dense=request.use_dense,
        use_sparse=request.use_sparse,
        use_fusion=request.use_fusion,
        use_reranker=request.use_reranker,
        use_llm_classifier=request.use_llm_classifier,
        debug=debug,
    )
    return SearchResponse(
        query=result.query,
        namespace=result.namespace,
        evidence=result.evidence,
        debug=result.debug,
    )


@router.post("", response_model=SearchResponse)
async def search(runtime: RuntimeDep, request: SearchRequest) -> SearchResponse:
    """Hybrid retrieval: dense + lexical -> RRF -> rerank (§9)."""
    return await _run(runtime, request, debug=False)


@router.post("/debug", response_model=SearchResponse)
async def search_debug(runtime: RuntimeDep, request: SearchRequest) -> SearchResponse:
    """As `/v1/search`, plus per-stage counts, timings and the full rank trace (§11)."""
    return await _run(runtime, request, debug=True)
