"""Metadata & knowledge extraction (design doc §7).

An extraction agent turns a document's opening sections into structured
`PaperMetadata`, which becomes the metadata-filter surface for retrieval
(`publication_year >= 2024`, `dataset = HotpotQA`, `method = agentic_rag`).

Extraction is best-effort: a failure downgrades to heuristic metadata with
`extraction_confidence = 0` rather than failing ingestion, because a document that is
indexed without rich filters is still retrievable, while a document that failed to
ingest is not.
"""

from __future__ import annotations

from evidentia.ingestion.tokens import truncate_to_tokens
from evidentia.llm import StructuredLLM
from evidentia.models.document import BlockType, DocumentType, PaperMetadata, ParsedDocument
from evidentia.observability import CircuitBreaker, get_logger

logger = get_logger(__name__)

#: Shared across a process so one bad key does not cost a round-trip per document (§36).
_EXTRACTION_BREAKER = CircuitBreaker("metadata_extraction", failure_threshold=3)

SYSTEM_PROMPT = """You extract bibliographic and technical metadata from research \
documents.

Rules:
- Only record facts stated in the excerpt. Never infer or invent an author, venue, year \
or DOI.
- `topics`, `methods`, `datasets` and `models` are the named entities the document \
studies, not general subject areas. Use the document's own terminology.
- `extraction_confidence` reflects how much of the metadata you could ground in the \
text: 1.0 when title, authors and year are all explicit; near 0.2 when only a title is \
recoverable.
- Leave a field null or empty rather than guessing."""

#: Sections most likely to carry metadata; scanned first when building the excerpt.
_PRIORITY_SECTIONS = ("abstract", "introduction")


def _excerpt(document: ParsedDocument, max_tokens: int) -> str:
    """Build the extraction excerpt: front matter plus the abstract."""
    parts: list[str] = [f"TITLE: {document.title}", f"SOURCE: {document.source_uri}"]

    def add_section_text(*, priority_only: bool) -> None:
        for section in document.sections:
            if priority_only and section.normalized_title not in _PRIORITY_SECTIONS:
                continue
            body = "\n".join(
                block.text
                for block in section.blocks
                if block.block_type in {BlockType.PARAGRAPH, BlockType.LIST}
            )
            if body.strip():
                parts.append(f"\n## {section.title or 'BODY'}\n{body}")

    add_section_text(priority_only=True)
    if len(parts) <= 2:  # no abstract/introduction found — fall back to the opening text
        add_section_text(priority_only=False)

    return truncate_to_tokens("\n".join(parts), max_tokens)


def heuristic_metadata(document: ParsedDocument) -> PaperMetadata:
    """Zero-confidence fallback used when extraction is unavailable or fails."""
    return PaperMetadata(
        document_id=document.document_id,
        title=document.title,
        document_type=document.document_type,
        extraction_confidence=0.0,
    )


async def extract_metadata(
    document: ParsedDocument,
    *,
    llm: StructuredLLM | None,
    max_excerpt_tokens: int = 6_000,
    breaker: CircuitBreaker | None = None,
) -> PaperMetadata:
    """Extract `PaperMetadata` for a parsed document (§7)."""
    circuit = breaker or _EXTRACTION_BREAKER
    if llm is None or not circuit.allow():
        return heuristic_metadata(document)

    prompt = (
        "Extract metadata for the document below.\n"
        f"Set `document_id` to exactly: {document.document_id}\n"
        f"The document was classified as: {document.document_type}\n\n"
        "----- DOCUMENT EXCERPT -----\n"
        f"{_excerpt(document, max_excerpt_tokens)}"
    )

    try:
        metadata = await llm.parse(
            PaperMetadata,
            prompt=prompt,
            system=SYSTEM_PROMPT,
            node="metadata_extraction",
        )
    # Broad by design: extraction must never block ingestion.
    except Exception as error:
        circuit.record_failure()
        logger.warning(
            "metadata_extraction_failed",
            document_id=document.document_id,
            error=repr(error),
        )
        return heuristic_metadata(document)

    circuit.record_success()

    # The model may echo a different id or type; the pipeline's values are authoritative.
    corrected = metadata.model_copy(
        update={
            "document_id": document.document_id,
            "title": metadata.title or document.title,
            "document_type": metadata.document_type or document.document_type,
        }
    )
    logger.info(
        "metadata_extracted",
        document_id=document.document_id,
        confidence=corrected.extraction_confidence,
        datasets=len(corrected.datasets),
        methods=len(corrected.methods),
    )
    return corrected


def metadata_for_vectors(metadata: PaperMetadata) -> dict[str, object]:
    """The subset of §7 metadata denormalized onto every vector (§8)."""
    payload: dict[str, object] = {}
    if metadata.publication_year is not None:
        payload["publication_year"] = metadata.publication_year
    for key, values in (
        ("authors", metadata.authors),
        ("topics", metadata.topics),
        ("datasets", metadata.datasets),
        ("methods", metadata.methods),
    ):
        if values:
            payload[key] = values[:32]  # Pinecone caps metadata size per vector.
    if metadata.document_type is not DocumentType.OTHER:
        payload["document_type"] = str(metadata.document_type)
    return payload
