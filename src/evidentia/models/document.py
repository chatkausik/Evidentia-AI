"""Document, section, block and chunk contracts (design doc §6, §7, §8).

The block layer is what makes the §6 "never split" rule enforceable: parsing classifies
every span of a document, chunks are then assembled from *whole* blocks, and only
prose blocks are ever divided.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DocumentType(StrEnum):
    """Drives chunking strategy selection (§6)."""

    RESEARCH_PAPER = "research_paper"
    TECHNICAL_DOCUMENT = "technical_document"
    REPORT = "report"
    WEB_PAGE = "web_page"
    OTHER = "other"


class BlockType(StrEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    EQUATION = "equation"
    LIST = "list"
    CAPTION = "caption"
    REFERENCE = "reference"
    CODE = "code"


#: §6 "Important rule" — these must never be split by the chunker, at any level.
ATOMIC_BLOCK_TYPES: frozenset[BlockType] = frozenset(
    {
        BlockType.TABLE,
        BlockType.EQUATION,
        BlockType.LIST,
        BlockType.CAPTION,
        BlockType.REFERENCE,
        BlockType.CODE,
    }
)


class ChunkLevel(StrEnum):
    """The §6 three-level hierarchy."""

    PARENT = "parent"
    RETRIEVAL = "retrieval"
    SENTENCE = "sentence"


class Block(BaseModel):
    """A classified, indivisible-or-not span of source text."""

    model_config = ConfigDict(frozen=True)

    block_id: str
    block_type: BlockType
    text: str
    page_number: int | None = None
    token_count: int = 0

    @property
    def is_atomic(self) -> bool:
        """True when §6 forbids splitting this block."""
        return self.block_type in ATOMIC_BLOCK_TYPES


class Section(BaseModel):
    """A logical section of a document, e.g. `Experiments > Dataset`."""

    section_id: str
    title: str
    level: int = Field(ge=0, description="0 = document root, 1 = top-level heading")
    path: list[str] = Field(default_factory=list, description="Ancestor titles, root first")
    blocks: list[Block] = Field(default_factory=list)

    @property
    def full_path(self) -> str:
        return " > ".join([*self.path, self.title]) if self.title else " > ".join(self.path)

    @property
    def normalized_title(self) -> str:
        """Lowercased title, useful for section-aware retrieval filters (§7)."""
        return self.title.strip().lower()

    @property
    def token_count(self) -> int:
        return sum(block.token_count for block in self.blocks)


class ParsedDocument(BaseModel):
    """Normalized output of any parser, regardless of input format (§2 intake)."""

    document_id: str
    source_uri: str
    content_hash: str = Field(description="SHA256 of the raw bytes; idempotency key (§34)")
    document_type: DocumentType
    title: str
    sections: list[Section] = Field(default_factory=list)
    page_count: int | None = None
    parsed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def blocks(self) -> list[Block]:
        return [block for section in self.sections for block in section.blocks]

    @property
    def token_count(self) -> int:
        return sum(section.token_count for section in self.sections)

    def text(self) -> str:
        return "\n\n".join(block.text for block in self.blocks)


class Chunk(BaseModel):
    """One node of the §6 hierarchy: parent -> retrieval -> sentence."""

    chunk_id: str
    document_id: str
    parent_chunk_id: str | None = None
    level: ChunkLevel

    text: str
    token_count: int

    section: str
    subsection: str | None = None
    section_id: str | None = None

    page_number: int | None = None
    chunk_index: int = 0
    block_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _parentage_matches_level(self) -> Self:
        if self.level is ChunkLevel.PARENT and self.parent_chunk_id is not None:
            raise ValueError("parent chunks must not themselves have a parent")
        if self.level is not ChunkLevel.PARENT and self.parent_chunk_id is None:
            raise ValueError(f"{self.level} chunks require a parent_chunk_id")
        return self


class PaperMetadata(BaseModel):
    """Structured metadata extracted during ingestion (§7).

    These fields become Pinecone metadata filters, e.g. `publication_year >= 2024`.
    """

    document_id: str

    title: str
    authors: list[str] = Field(default_factory=list)

    publication_year: int | None = None
    publication_date: date | None = None

    venue: str | None = None
    doi: str | None = None

    topics: list[str] = Field(default_factory=list)
    methods: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    models: list[str] = Field(default_factory=list)

    document_type: DocumentType = DocumentType.OTHER

    extraction_confidence: float = Field(ge=0, le=1, default=0.0)


class ChunkRecord(BaseModel):
    """A retrieval chunk flattened for the vector store (§8).

    Denormalizes document metadata onto every vector so filters can be applied at
    query time without a join.
    """

    chunk_id: str
    document_id: str
    parent_chunk_id: str | None = None

    title: str
    section: str
    subsection: str | None = None

    chunk_type: ChunkLevel = ChunkLevel.RETRIEVAL

    publication_year: int | None = None
    authors: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    methods: list[str] = Field(default_factory=list)

    text: str
    token_count: int

    source_uri: str | None = None
    page_number: int | None = None
    chunk_index: int = 0

    # §35: never overwrite an embedding model silently.
    embedding_model: str | None = None
    embedding_version: str | None = None
    chunking_version: str | None = None

    def vector_metadata(self) -> dict[str, object]:
        """Pinecone metadata payload. Nulls are dropped — Pinecone rejects them."""
        payload: dict[str, object] = {
            "document_id": self.document_id,
            "section": self.section.lower(),
            "chunk_type": str(self.chunk_type),
            "title": self.title,
            "text": self.text,
            "token_count": self.token_count,
            "chunk_index": self.chunk_index,
        }
        optional: dict[str, object | None] = {
            "parent_chunk_id": self.parent_chunk_id,
            "subsection": self.subsection,
            "publication_year": self.publication_year,
            "source_uri": self.source_uri,
            "page_number": self.page_number,
            "embedding_model": self.embedding_model,
            "embedding_version": self.embedding_version,
            "chunking_version": self.chunking_version,
        }
        payload.update({key: value for key, value in optional.items() if value is not None})
        for key, values in (
            ("authors", self.authors),
            ("topics", self.topics),
            ("datasets", self.datasets),
            ("methods", self.methods),
        ):
            if values:
                payload[key] = values
        return payload
