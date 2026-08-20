from __future__ import annotations

import pytest

from evidentia.ingestion.parser import (
    UnsupportedDocumentError,
    content_hash,
    parse_document,
)
from evidentia.models.document import BlockType, DocumentType

PAPER_MD = """# Agentic RAG for Multi-Hop QA

## Abstract

We study whether agentic retrieval improves multi-hop question answering.
Results suggest consistent gains at the cost of latency.

## Methodology

We compare three systems under identical retrieval budgets.

- Dense retrieval only
- Sparse retrieval only
- Hybrid retrieval with reranking

The scoring function is defined below.

$$
RRF(d) = \\sum_i \\frac{1}{k + rank_i(d)}
$$

### Dataset

We evaluate on HotpotQA.

## Results

| System | Recall@10 | NDCG@10 |
|---|---|---|
| Dense | 0.78 | 0.71 |
| Hybrid | 0.87 | 0.80 |

Table 1: Retrieval quality across systems.

```python
def rrf(results, k=60):
    return sorted(results)
```

## References

[1] Lewis et al. Retrieval-Augmented Generation. 2020.
[2] Karpukhin et al. Dense Passage Retrieval. 2020.
"""


@pytest.fixture
def paper():
    return parse_document(PAPER_MD.encode(), source_uri="paper.md")


def test_content_hash_is_stable_and_content_addressed() -> None:
    assert content_hash(b"abc") == content_hash(b"abc")
    assert content_hash(b"abc") != content_hash(b"abd")
    assert len(content_hash(b"abc")) == 64


def test_sections_follow_the_heading_tree(paper) -> None:
    titles = [section.title for section in paper.sections]
    assert "Abstract" in titles
    assert "Methodology" in titles
    assert "Results" in titles
    assert "References" in titles


def test_subsection_records_its_ancestry(paper) -> None:
    dataset = next(s for s in paper.sections if s.title == "Dataset")
    assert dataset.path == ["Agentic RAG for Multi-Hop QA", "Methodology"]
    assert dataset.full_path.endswith("Methodology > Dataset")
    assert dataset.level == 3


def test_document_type_inferred_as_research_paper(paper) -> None:
    assert paper.document_type is DocumentType.RESEARCH_PAPER


def test_title_comes_from_the_first_heading(paper) -> None:
    assert paper.title == "Agentic RAG for Multi-Hop QA"


def test_block_types_are_classified(paper) -> None:
    by_type: dict[BlockType, list[str]] = {}
    for block in paper.blocks:
        by_type.setdefault(block.block_type, []).append(block.text)

    assert any("Dense retrieval only" in text for text in by_type[BlockType.LIST])
    assert any("RRF(d)" in text for text in by_type[BlockType.EQUATION])
    assert any("Recall@10" in text for text in by_type[BlockType.TABLE])
    assert any(text.startswith("Table 1:") for text in by_type[BlockType.CAPTION])
    assert any("def rrf" in text for text in by_type[BlockType.CODE])
    assert any("Lewis et al." in text for text in by_type[BlockType.REFERENCE])


def test_atomic_blocks_are_flagged(paper) -> None:
    """§6: tables, equations, lists, captions, references and code must be atomic."""
    atomic_types = {
        BlockType.TABLE,
        BlockType.EQUATION,
        BlockType.LIST,
        BlockType.CAPTION,
        BlockType.REFERENCE,
        BlockType.CODE,
    }
    for block in paper.blocks:
        assert block.is_atomic == (block.block_type in atomic_types)


def test_token_counts_are_populated(paper) -> None:
    assert all(block.token_count > 0 for block in paper.blocks)
    assert paper.token_count == sum(b.token_count for b in paper.blocks)


def test_html_parsing_uses_tag_structure() -> None:
    html = """
    <html><body>
      <h1>Benchmark Report</h1>
      <p>Overall findings are summarized below.</p>
      <h2>Results</h2>
      <table><tr><td>Dense</td><td>0.78</td></tr></table>
      <ul><li>First</li><li>Second</li></ul>
      <pre>print("hi")</pre>
      <script>ignored()</script>
    </body></html>
    """
    doc = parse_document(html.encode(), source_uri="report.html")
    types = {block.block_type for block in doc.blocks}
    assert BlockType.TABLE in types
    assert BlockType.LIST in types
    assert BlockType.CODE in types
    assert doc.document_type is DocumentType.WEB_PAGE
    assert "ignored" not in doc.text()


def test_plain_text_heading_heuristics() -> None:
    text = """INTRODUCTION

Retrieval augmented generation combines search with generation.

3.1 Experimental Setup

We use identical budgets across systems.
"""
    doc = parse_document(text.encode(), source_uri="notes.txt")
    titles = [section.title for section in doc.sections]
    assert "INTRODUCTION" in titles
    assert any("Experimental Setup" in title for title in titles)


def test_numbered_prose_is_not_mistaken_for_a_heading() -> None:
    text = "1. We evaluate three retrieval systems across two benchmark datasets today.\n"
    doc = parse_document(text.encode(), source_uri="notes.txt")
    assert [s.title for s in doc.sections if s.title] == []


def test_unsupported_format_is_rejected() -> None:
    with pytest.raises(UnsupportedDocumentError, match="No parser"):
        parse_document(b"binary", source_uri="archive.zip")


def test_pdf_bytes_are_detected_without_a_suffix() -> None:
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Abstract")
    page.insert_text((72, 100), "We measure retrieval quality on multi-hop questions.")
    data = doc.tobytes()
    doc.close()

    parsed = parse_document(data, source_uri="scan", suffix="")
    assert parsed.page_count == 1
    assert "retrieval quality" in parsed.text()
    assert all(block.page_number == 1 for block in parsed.blocks)
