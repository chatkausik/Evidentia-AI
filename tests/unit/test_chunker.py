from __future__ import annotations

from typing import Any

import pytest

from evidentia.ingestion.chunker import (
    HEADING_AWARE,
    RECURSIVE_SEMANTIC,
    SECTION_AWARE,
    SEMANTIC,
    AtomicBlockSplitError,
    _split_prose_block,
    assert_no_atomic_splits,
    chunk_document,
    select_strategy,
    validate_no_atomic_splits,
)
from evidentia.ingestion.parser import parse_document
from evidentia.models.document import Block, BlockType, ChunkLevel, DocumentType

PROSE = (
    "Agentic retrieval decomposes a question into sub-questions. "
    "Each sub-question is searched independently. "
    "Evidence is then fused and reranked. "
)

PAPER_MD = f"""# Hybrid Retrieval Study

## Abstract

{PROSE * 6}

## Methodology

{PROSE * 20}

| System | Recall@10 | NDCG@10 | Latency | Cost | Notes |
|---|---|---|---|---|---|
| Dense | 0.78 | 0.71 | 1.2s | low | baseline |
| Sparse | 0.68 | 0.60 | 0.9s | low | lexical only |
| Hybrid | 0.87 | 0.80 | 1.5s | med | rrf fusion |

Table 1: Retrieval quality across three systems under identical budgets.

### Dataset

{PROSE * 4}

## References

[1] Lewis et al. Retrieval-Augmented Generation. 2020.
"""


@pytest.fixture
def paper() -> Any:
    return parse_document(PAPER_MD.encode(), source_uri="paper.md")


@pytest.fixture
def chunks(paper: Any, settings: Any) -> Any:
    return chunk_document(paper, settings=settings)


def test_strategy_dispatch_matches_the_design() -> None:
    assert select_strategy(DocumentType.RESEARCH_PAPER) is SECTION_AWARE
    assert select_strategy(DocumentType.TECHNICAL_DOCUMENT) is HEADING_AWARE
    assert select_strategy(DocumentType.REPORT) is SEMANTIC
    assert select_strategy(DocumentType.OTHER) is RECURSIVE_SEMANTIC


def test_all_three_levels_are_produced(chunks: Any) -> None:
    levels = {chunk.level for chunk in chunks}
    assert levels == {ChunkLevel.PARENT, ChunkLevel.RETRIEVAL, ChunkLevel.SENTENCE}


def test_hierarchy_is_well_formed(chunks: Any) -> None:
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    for chunk in chunks:
        if chunk.level is ChunkLevel.PARENT:
            assert chunk.parent_chunk_id is None
            continue
        parent = by_id[chunk.parent_chunk_id]
        expected = (
            ChunkLevel.PARENT if chunk.level is ChunkLevel.RETRIEVAL else ChunkLevel.RETRIEVAL
        )
        assert parent.level is expected


def test_retrieval_chunks_respect_the_token_ceiling(chunks: Any, settings: Any) -> None:
    """Only an oversized atomic block may exceed the ceiling."""
    for chunk in chunks:
        if chunk.level is not ChunkLevel.RETRIEVAL:
            continue
        if chunk.token_count > settings.retrieval_chunk_tokens_max:
            assert len(chunk.block_ids) == 1, (
                f"{chunk.chunk_id} exceeded the ceiling without being a single atomic block"
            )


def test_parent_chunks_respect_the_token_ceiling(chunks: Any, settings: Any) -> None:
    for chunk in chunks:
        if chunk.level is not ChunkLevel.PARENT:
            continue
        if chunk.token_count > settings.parent_chunk_tokens_max:
            assert len(chunk.block_ids) == 1


def test_atomic_blocks_are_never_split(paper: Any, chunks: Any) -> None:
    """§6 Important rule — the central chunking invariant."""
    assert validate_no_atomic_splits(paper, chunks) == []
    assert_no_atomic_splits(paper, chunks)


def test_table_survives_intact_in_a_retrieval_chunk(paper: Any, chunks: Any) -> None:
    table = next(b for b in paper.blocks if b.block_type is BlockType.TABLE)
    holders = [
        c for c in chunks if c.level is ChunkLevel.RETRIEVAL and table.text.strip() in c.text
    ]
    assert holders, "the table was fragmented across retrieval chunks"


def test_caption_is_not_absorbed_into_a_split(paper: Any, chunks: Any) -> None:
    caption = next(b for b in paper.blocks if b.block_type is BlockType.CAPTION)
    assert any(caption.text.strip() in c.text for c in chunks if c.level is ChunkLevel.RETRIEVAL)


def test_section_aware_chunks_never_cross_sections(paper: Any, chunks: Any) -> None:
    """§6: never split across subsection boundaries."""
    block_to_section = {
        block.block_id: section.section_id for section in paper.sections for block in section.blocks
    }
    for chunk in chunks:
        if chunk.level is ChunkLevel.SENTENCE:
            continue
        sections = {block_to_section[bid.split("#")[0]] for bid in chunk.block_ids}
        assert len(sections) == 1, f"{chunk.chunk_id} spans sections {sections}"


def test_section_metadata_is_carried_onto_chunks(chunks: Any) -> None:
    dataset_chunks = [c for c in chunks if c.subsection == "Dataset"]
    assert dataset_chunks
    assert all(c.section == "Dataset" for c in dataset_chunks)


def test_splitting_an_atomic_block_is_refused() -> None:
    table = Block(
        block_id="b1",
        block_type=BlockType.TABLE,
        text="| a | b |\n| 1 | 2 |",
        token_count=12,
    )
    with pytest.raises(AtomicBlockSplitError, match="refusing to split atomic block"):
        _split_prose_block(table, max_tokens=4, overlap_tokens=0)


def test_prose_splitting_terminates_and_covers_the_text() -> None:
    text = " ".join(f"Sentence number {i} carries some measurable content." for i in range(60))
    block = Block(
        block_id="b1",
        block_type=BlockType.PARAGRAPH,
        text=text,
        token_count=1_000,
    )
    pieces = _split_prose_block(block, max_tokens=60, overlap_tokens=10)
    assert len(pieces) > 1
    assert "Sentence number 0" in pieces[0].text
    assert "Sentence number 59" in pieces[-1].text
    assert all(piece.block_type is BlockType.PARAGRAPH for piece in pieces)


def test_oversized_atomic_block_becomes_its_own_chunk(settings: Any) -> None:
    rows = "\n".join(f"| row{i} | value{i} | detail{i} | extra{i} |" for i in range(400))
    markdown = f"# Doc\n\n## Data\n\n| a | b | c | d |\n|---|---|---|---|\n{rows}\n"
    document = parse_document(markdown.encode(), source_uri="big.md")
    produced = chunk_document(document, settings=settings)

    assert validate_no_atomic_splits(document, produced) == []
    oversized = [
        c
        for c in produced
        if c.level is ChunkLevel.RETRIEVAL and c.token_count > settings.retrieval_chunk_tokens_max
    ]
    assert oversized and all(len(c.block_ids) == 1 for c in oversized)


def test_sentences_can_be_omitted(paper: Any, settings: Any) -> None:
    produced = chunk_document(paper, settings=settings, include_sentences=False)
    assert all(chunk.level is not ChunkLevel.SENTENCE for chunk in produced)


def test_recursive_strategy_ignores_section_boundaries(paper: Any, settings: Any) -> None:
    produced = chunk_document(paper, settings=settings, strategy=RECURSIVE_SEMANTIC)
    assert validate_no_atomic_splits(paper, produced) == []
    assert any(c.level is ChunkLevel.PARENT for c in produced)


def test_validation_detects_a_deliberate_violation(paper: Any, chunks: Any) -> None:
    table_chunk = next(
        c
        for c in chunks
        if c.level is ChunkLevel.RETRIEVAL and "Recall@10" in c.text and "|" in c.text
    )
    mangled = [
        c.model_copy(update={"text": c.text[: len(c.text) // 2]}) if c is table_chunk else c
        for c in chunks
    ]
    violations = validate_no_atomic_splits(paper, mangled)
    assert any("was split across retrieval chunks" in v for v in violations)
    with pytest.raises(AtomicBlockSplitError):
        assert_no_atomic_splits(paper, mangled)
