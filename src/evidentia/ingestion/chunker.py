"""Document-aware hierarchical chunking (design doc §6).

Three levels, each nested in the one above::

    Document -> Parent chunks (800-1600 tok)
             -> Retrieval chunks (300-600 tok)   <- the only level that gets embedded
             -> Sentence spans                   <- evidence spans, not embedded

The §6 "Important rule" — never split across tables, equations, bullet groups,
subsection boundaries, captions or references — is structural here rather than advisory:
chunks are assembled from *whole blocks*, and only `PARAGRAPH` blocks are ever divided.
`validate_no_atomic_splits` re-checks the output so a future refactor cannot quietly
break the guarantee.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from evidentia.config import Settings, get_settings
from evidentia.ingestion.tokens import count_tokens, split_sentences
from evidentia.models.document import (
    Block,
    Chunk,
    ChunkLevel,
    DocumentType,
    ParsedDocument,
    Section,
)


@dataclass(frozen=True, slots=True)
class ChunkingStrategy:
    """How aggressively blocks may be merged across structural boundaries."""

    name: str
    #: Never merge blocks from different sections into one parent chunk (§6).
    respect_section_boundaries: bool = True
    #: Allow small sibling subsections sharing a parent heading to merge.
    merge_small_siblings: bool = False


SECTION_AWARE = ChunkingStrategy("section_aware", respect_section_boundaries=True)
HEADING_AWARE = ChunkingStrategy(
    "heading_aware", respect_section_boundaries=True, merge_small_siblings=True
)
SEMANTIC = ChunkingStrategy("semantic", respect_section_boundaries=True, merge_small_siblings=True)
RECURSIVE_SEMANTIC = ChunkingStrategy("recursive_semantic", respect_section_boundaries=False)


def select_strategy(document_type: DocumentType) -> ChunkingStrategy:
    """The §6 strategy dispatch."""
    match document_type:
        case DocumentType.RESEARCH_PAPER:
            return SECTION_AWARE
        case DocumentType.TECHNICAL_DOCUMENT:
            return HEADING_AWARE
        case DocumentType.REPORT:
            return SEMANTIC
        case _:
            return RECURSIVE_SEMANTIC


class AtomicBlockSplitError(AssertionError):
    """Raised when chunking would divide a block that §6 declares indivisible."""


# --------------------------------------------------------------------------- packing


@dataclass(slots=True)
class _Group:
    """A run of whole blocks destined to become one chunk."""

    blocks: list[Block]

    @property
    def token_count(self) -> int:
        return sum(block.token_count for block in self.blocks)

    @property
    def text(self) -> str:
        return "\n\n".join(block.text for block in self.blocks)


def _split_prose_block(block: Block, max_tokens: int, overlap_tokens: int) -> list[Block]:
    """Divide an oversized PARAGRAPH block at sentence boundaries.

    Only prose reaches this function; §6 forbids dividing anything else.
    """
    if block.is_atomic:
        raise AtomicBlockSplitError(
            f"refusing to split atomic block {block.block_id} ({block.block_type})"
        )

    sentences = split_sentences(block.text) or [block.text]
    pieces: list[Block] = []
    buffer: list[str] = []
    buffer_tokens = 0
    part = 0

    def flush() -> None:
        nonlocal buffer, buffer_tokens, part
        if not buffer:
            return
        text = " ".join(buffer)
        pieces.append(
            block.model_copy(
                update={
                    "block_id": f"{block.block_id}#{part}",
                    "text": text,
                    "token_count": count_tokens(text),
                }
            )
        )
        part += 1
        if overlap_tokens > 0 and len(buffer) > 1:
            tail: list[str] = []
            tail_tokens = 0
            for sentence in reversed(buffer):
                sentence_tokens = count_tokens(sentence)
                if tail_tokens + sentence_tokens > overlap_tokens:
                    break
                tail.insert(0, sentence)
                tail_tokens += sentence_tokens
            buffer = tail
            buffer_tokens = tail_tokens
        else:
            buffer = []
            buffer_tokens = 0

    for sentence in sentences:
        sentence_tokens = count_tokens(sentence)
        if buffer and buffer_tokens + sentence_tokens > max_tokens:
            flush()
        buffer.append(sentence)
        buffer_tokens += sentence_tokens

    # Final flush must not re-seed an overlap tail, or the loop never terminates.
    if buffer:
        text = " ".join(buffer)
        pieces.append(
            block.model_copy(
                update={
                    "block_id": f"{block.block_id}#{part}",
                    "text": text,
                    "token_count": count_tokens(text),
                }
            )
        )
    return pieces


def _pack(blocks: Iterable[Block], *, target: int, maximum: int, overlap: int) -> list[_Group]:
    """Greedily pack whole blocks into groups under a token ceiling."""
    groups: list[_Group] = []
    current: list[Block] = []
    current_tokens = 0

    def flush() -> None:
        nonlocal current, current_tokens
        if current:
            groups.append(_Group(blocks=current))
            current = []
            current_tokens = 0

    for block in blocks:
        if block.token_count > maximum:
            flush()
            if block.is_atomic:
                # Oversized but indivisible: it becomes its own chunk, over budget (§6).
                groups.append(_Group(blocks=[block]))
            else:
                for piece in _split_prose_block(block, target, overlap):
                    groups.append(_Group(blocks=[piece]))
            continue

        if current and current_tokens + block.token_count > maximum:
            flush()
        current.append(block)
        current_tokens += block.token_count

    flush()
    return groups


def _merge_small_groups(groups: list[_Group], *, minimum: int, maximum: int) -> list[_Group]:
    """Coalesce undersized adjacent groups so tiny sections don't become tiny chunks."""
    if not groups:
        return groups
    merged: list[_Group] = [groups[0]]
    for group in groups[1:]:
        previous = merged[-1]
        if previous.token_count < minimum and previous.token_count + group.token_count <= maximum:
            merged[-1] = _Group(blocks=[*previous.blocks, *group.blocks])
        else:
            merged.append(group)
    return merged


# --------------------------------------------------------------------------- chunking


def _section_of(block_ids: set[str], sections: Sequence[Section]) -> Section | None:
    for section in sections:
        if any(block.block_id.split("#")[0] in block_ids for block in section.blocks):
            return section
    return None


def _first_page(blocks: Sequence[Block]) -> int | None:
    for block in blocks:
        if block.page_number is not None:
            return block.page_number
    return None


def chunk_document(
    document: ParsedDocument,
    *,
    settings: Settings | None = None,
    strategy: ChunkingStrategy | None = None,
    include_sentences: bool = True,
) -> list[Chunk]:
    """Produce the full parent -> retrieval -> sentence hierarchy for a document."""
    config = settings or get_settings()
    resolved = strategy or select_strategy(document.document_type)

    chunks: list[Chunk] = []
    parent_index = 0
    retrieval_index = 0

    # Group blocks into units that may share a parent chunk.
    units: list[tuple[Section | None, list[Block]]]
    if resolved.respect_section_boundaries:
        units = [(section, list(section.blocks)) for section in document.sections]
    else:
        units = [(None, list(document.blocks))]

    for section, blocks in units:
        if not blocks:
            continue

        parent_groups = _pack(
            blocks,
            target=config.parent_chunk_tokens,
            maximum=config.parent_chunk_tokens_max,
            overlap=0,
        )
        if resolved.merge_small_siblings:
            parent_groups = _merge_small_groups(
                parent_groups,
                minimum=config.parent_chunk_tokens_min,
                maximum=config.parent_chunk_tokens_max,
            )

        section_title = section.title if section and section.title else document.title
        subsection = section.title if section and section.path else None

        for parent_group in parent_groups:
            parent_id = f"{document.document_id}_p{parent_index}"
            parent_index += 1
            chunks.append(
                Chunk(
                    chunk_id=parent_id,
                    document_id=document.document_id,
                    parent_chunk_id=None,
                    level=ChunkLevel.PARENT,
                    text=parent_group.text,
                    token_count=count_tokens(parent_group.text),
                    section=section_title,
                    subsection=subsection,
                    section_id=section.section_id if section else None,
                    page_number=_first_page(parent_group.blocks),
                    chunk_index=parent_index - 1,
                    block_ids=[block.block_id for block in parent_group.blocks],
                )
            )

            retrieval_groups = _pack(
                parent_group.blocks,
                target=config.retrieval_chunk_tokens,
                maximum=config.retrieval_chunk_tokens_max,
                overlap=config.chunk_overlap_tokens,
            )
            retrieval_groups = _merge_small_groups(
                retrieval_groups,
                minimum=config.retrieval_chunk_tokens_min,
                maximum=config.retrieval_chunk_tokens_max,
            )

            for local_index, retrieval_group in enumerate(retrieval_groups):
                retrieval_id = f"{document.document_id}_r{retrieval_index}"
                retrieval_index += 1
                chunks.append(
                    Chunk(
                        chunk_id=retrieval_id,
                        document_id=document.document_id,
                        parent_chunk_id=parent_id,
                        level=ChunkLevel.RETRIEVAL,
                        text=retrieval_group.text,
                        token_count=count_tokens(retrieval_group.text),
                        section=section_title,
                        subsection=subsection,
                        section_id=section.section_id if section else None,
                        page_number=_first_page(retrieval_group.blocks),
                        chunk_index=local_index,
                        block_ids=[block.block_id for block in retrieval_group.blocks],
                    )
                )

                if not include_sentences:
                    continue
                for sentence_index, sentence in enumerate(split_sentences(retrieval_group.text)):
                    chunks.append(
                        Chunk(
                            chunk_id=f"{retrieval_id}_s{sentence_index}",
                            document_id=document.document_id,
                            parent_chunk_id=retrieval_id,
                            level=ChunkLevel.SENTENCE,
                            text=sentence,
                            token_count=count_tokens(sentence),
                            section=section_title,
                            subsection=subsection,
                            section_id=section.section_id if section else None,
                            page_number=_first_page(retrieval_group.blocks),
                            chunk_index=sentence_index,
                            block_ids=[block.block_id for block in retrieval_group.blocks],
                        )
                    )

    return chunks


# -------------------------------------------------------------------------- validation


def validate_no_atomic_splits(document: ParsedDocument, chunks: Sequence[Chunk]) -> list[str]:
    """Return a list of §6 violations; empty means the invariant held.

    An atomic block is intact when its full text appears verbatim inside at least one
    parent chunk *and* one retrieval chunk.
    """
    violations: list[str] = []
    parent_texts = [c.text for c in chunks if c.level is ChunkLevel.PARENT]
    retrieval_texts = [c.text for c in chunks if c.level is ChunkLevel.RETRIEVAL]

    for block in document.blocks:
        if not block.is_atomic:
            continue
        needle = block.text.strip()
        if not needle:
            continue
        if not any(needle in text for text in parent_texts):
            violations.append(
                f"{block.block_type} block {block.block_id} was split across parent chunks"
            )
        if not any(needle in text for text in retrieval_texts):
            violations.append(
                f"{block.block_type} block {block.block_id} was split across retrieval chunks"
            )
    return violations


def assert_no_atomic_splits(document: ParsedDocument, chunks: Sequence[Chunk]) -> None:
    violations = validate_no_atomic_splits(document, chunks)
    if violations:
        raise AtomicBlockSplitError(
            f"{len(violations)} §6 chunking violation(s): " + "; ".join(violations[:5])
        )
