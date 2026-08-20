"""Document parsing: PDF / Markdown / HTML / plain text -> `ParsedDocument`.

Every parser lands on the same normalized shape — an ordered list of `Section`s, each
holding typed `Block`s. Block typing is the whole point: the chunker (§6) is forbidden
from splitting tables, equations, lists, captions, references and code, and it can only
honour that if parsing has already told it what each span is.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from evidentia.ingestion.tokens import count_tokens
from evidentia.models.document import (
    Block,
    BlockType,
    DocumentType,
    ParsedDocument,
    Section,
)

# --------------------------------------------------------------------------- patterns

#: Canonical research-paper section names (§6 paper hierarchy).
RESEARCH_SECTIONS: frozenset[str] = frozenset(
    {
        "abstract",
        "introduction",
        "background",
        "related work",
        "prior work",
        "methodology",
        "method",
        "methods",
        "approach",
        "experiments",
        "experimental setup",
        "setup",
        "dataset",
        "datasets",
        "data",
        "configuration",
        "implementation details",
        "metrics",
        "results",
        "evaluation",
        "analysis",
        "ablation",
        "ablations",
        "discussion",
        "limitations",
        "future work",
        "conclusion",
        "conclusions",
        "references",
        "bibliography",
        "appendix",
        "acknowledgments",
        "acknowledgements",
    }
)

_NUMBERED_HEADING = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+(\S.{0,80})$")
_CAPTION = re.compile(r"^\s*(table|figure|fig\.?|algorithm|listing|chart)\s*\d+[.:)\s]", re.I)
_REFERENCE_ENTRY = re.compile(
    r"^\s*(?:\[\d+\]|\(\d+\)|\d+\.)\s+\S|^\s*[A-Z][A-Za-z'\-]+,\s+[A-Z]\.", re.M
)
# Bullet glyphs below intentionally include EN DASH and friends, which real documents use.
_LIST_ITEM = re.compile(r"^\s*(?:[-*•–▪]|\(?\d{1,2}[.)]|[a-z][.)])\s+\S")  # noqa: RUF001
_EQUATION_FENCE = re.compile(r"^\s*(?:\$\$|\\\[|\\begin\{(?:equation|align|gather|math))")
_MATH_CHARS = re.compile(r"[=+\-*/^_∑∫∏√≤≥≈≠∈∀∃αβγδθλμσπΔΣΩ]")
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_MD_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_MD_TABLE_DIVIDER = re.compile(r"^\s*\|?[\s:-]*-{2,}[\s:|-]*\|?\s*$")
_PDF_TABLE_ROW = re.compile(r"\S(?: {2,}|\t)\S(?:.*(?: {2,}|\t)\S)+")


@dataclass(slots=True)
class RawBlock:
    """A pre-classification span of text emitted by a format-specific parser."""

    text: str
    page_number: int | None = None
    hint: BlockType | None = None
    heading_level: int | None = None


class UnsupportedDocumentError(ValueError):
    """Raised when a file's format has no parser."""


# --------------------------------------------------------------------------- helpers


def content_hash(data: bytes) -> str:
    """SHA256 of the raw bytes — the idempotency key from §34."""
    return hashlib.sha256(data).hexdigest()


def derive_document_id(
    content_hash_hex: str, *, namespace: str = "default", prefix: str = "doc"
) -> str:
    """Stable document id derived from `(namespace, content)`.

    Deriving from the bytes rather than a random UUID means re-ingesting the same file
    yields the same document and chunk ids, so gold datasets can reference them (§20) and
    `--force` replaces a document instead of duplicating it.

    The namespace is part of the derivation because namespaces are the tenancy boundary
    (§8, §39): two tenants holding the same document must get independent records. A
    purely content-derived id collides on the `documents` primary key across namespaces,
    and the upsert then silently overwrites the other tenant's row.
    """
    seed = hashlib.sha256(f"{namespace}\x00{content_hash_hex}".encode()).hexdigest()
    return f"{prefix}_{seed[:12]}"


def _looks_like_heading(text: str) -> tuple[bool, int]:
    """Heuristic heading detection for formats without explicit markup.

    Returns `(is_heading, level)`.
    """
    stripped = text.strip()
    if not stripped or len(stripped) > 120 or "\n" in stripped:
        return False, 0

    normalized = stripped.lower().rstrip(":.").strip()
    if normalized in RESEARCH_SECTIONS:
        return True, 1

    numbered = _NUMBERED_HEADING.match(stripped)
    if numbered:
        candidate = numbered.group(2).lower().rstrip(":.").strip()
        depth = numbered.group(1).count(".") + 1
        # "3.1 Results" is a heading; "1. We evaluate three systems." is a list item.
        if candidate in RESEARCH_SECTIONS or (
            len(candidate.split()) <= 8 and not candidate.endswith((".", ",", ";"))
        ):
            return True, min(depth, 6)

    words = stripped.split()
    if (
        len(words) <= 8
        and stripped == stripped.upper()
        and any(char.isalpha() for char in stripped)
        and not stripped.endswith(".")
    ):
        return True, 1

    return False, 0


def _classify(text: str, *, in_references: bool) -> BlockType:
    """Assign a block type using structural cues, most specific first."""
    stripped = text.strip()
    if not stripped:
        return BlockType.PARAGRAPH

    if _CAPTION.match(stripped):
        return BlockType.CAPTION

    if stripped.startswith("```") or stripped.startswith("~~~"):
        return BlockType.CODE

    if _EQUATION_FENCE.match(stripped):
        return BlockType.EQUATION

    lines = [line for line in stripped.splitlines() if line.strip()]
    if not lines:
        return BlockType.PARAGRAPH

    if in_references and _REFERENCE_ENTRY.search(stripped):
        return BlockType.REFERENCE

    table_rows = sum(1 for line in lines if _MD_TABLE_ROW.match(line))
    if table_rows >= 2 and any(_MD_TABLE_DIVIDER.match(line) for line in lines):
        return BlockType.TABLE
    if len(lines) >= 2 and sum(1 for line in lines if _PDF_TABLE_ROW.search(line)) >= 2:
        return BlockType.TABLE

    if sum(1 for line in lines if _LIST_ITEM.match(line)) >= max(2, len(lines) // 2):
        return BlockType.LIST

    # A short line dominated by mathematical symbols is a display equation.
    if len(lines) <= 3 and len(stripped) < 200:
        alpha = sum(1 for char in stripped if char.isalpha())
        math = len(_MATH_CHARS.findall(stripped))
        if math >= 2 and math >= alpha * 0.15:
            return BlockType.EQUATION

    return BlockType.PARAGRAPH


def _infer_document_type(section_titles: list[str], suffix: str, has_code: bool) -> DocumentType:
    normalized = {title.lower().strip() for title in section_titles}
    if suffix in {".html", ".htm"}:
        return DocumentType.WEB_PAGE
    if "abstract" in normalized and normalized & {"references", "bibliography"}:
        return DocumentType.RESEARCH_PAPER
    if normalized & {"methodology", "experiments", "results"} and "abstract" in normalized:
        return DocumentType.RESEARCH_PAPER
    if "executive summary" in normalized:
        return DocumentType.REPORT
    if has_code and len(normalized) >= 3:
        return DocumentType.TECHNICAL_DOCUMENT
    if len(normalized) >= 4:
        return DocumentType.REPORT
    return DocumentType.OTHER


# --------------------------------------------------------------- format-specific parse


def _group_lines(lines: list[tuple[str, int | None]]) -> list[RawBlock]:
    """Group consecutive non-blank lines into candidate blocks."""
    blocks: list[RawBlock] = []
    buffer: list[str] = []
    page: int | None = None

    def flush() -> None:
        nonlocal buffer, page
        if buffer:
            blocks.append(RawBlock(text="\n".join(buffer).strip(), page_number=page))
            buffer = []

    for text, line_page in lines:
        if not text.strip():
            flush()
            page = None
            continue
        is_heading, level = _looks_like_heading(text)
        if is_heading:
            flush()
            blocks.append(
                RawBlock(
                    text=text.strip(),
                    page_number=line_page,
                    hint=BlockType.HEADING,
                    heading_level=level,
                )
            )
            page = None
            continue
        if not buffer:
            page = line_page
        buffer.append(text)

    flush()
    return blocks


def parse_pdf(data: bytes) -> tuple[list[RawBlock], int]:
    import pymupdf

    lines: list[tuple[str, int | None]] = []
    with pymupdf.open(stream=data, filetype="pdf") as document:
        page_count = document.page_count
        for page_index in range(page_count):
            page_text = document[page_index].get_text("text")
            for line in page_text.splitlines():
                lines.append((line, page_index + 1))
            lines.append(("", page_index + 1))
    return _group_lines(lines), page_count


def parse_markdown(text: str) -> list[RawBlock]:
    blocks: list[RawBlock] = []
    buffer: list[str] = []
    in_fence = False
    fence_marker = ""

    def flush(hint: BlockType | None = None) -> None:
        nonlocal buffer
        if buffer:
            joined = "\n".join(buffer).strip()
            if joined:
                blocks.append(RawBlock(text=joined, hint=hint))
            buffer = []

    for line in text.splitlines():
        fence = line.strip()
        if in_fence:
            buffer.append(line)
            if fence.startswith(fence_marker):
                flush(BlockType.CODE)
                in_fence = False
            continue
        if fence.startswith("```") or fence.startswith("~~~"):
            flush()
            fence_marker = fence[:3]
            in_fence = True
            buffer.append(line)
            continue

        heading = _MD_HEADING.match(line)
        if heading:
            flush()
            blocks.append(
                RawBlock(
                    text=heading.group(2).strip(),
                    hint=BlockType.HEADING,
                    heading_level=len(heading.group(1)),
                )
            )
            continue

        if not line.strip():
            flush()
            continue
        buffer.append(line)

    flush(BlockType.CODE if in_fence else None)
    return blocks


def parse_html(text: str) -> list[RawBlock]:
    from selectolax.parser import HTMLParser

    tree = HTMLParser(text)
    for tag in ("script", "style", "noscript", "svg"):
        for node in tree.css(tag):
            node.decompose()

    blocks: list[RawBlock] = []
    body = tree.body or tree.root
    if body is None:
        return blocks

    tag_hints: dict[str, BlockType] = {
        "table": BlockType.TABLE,
        "pre": BlockType.CODE,
        "code": BlockType.CODE,
        "ul": BlockType.LIST,
        "ol": BlockType.LIST,
        "figcaption": BlockType.CAPTION,
        "caption": BlockType.CAPTION,
        "blockquote": BlockType.PARAGRAPH,
        "p": BlockType.PARAGRAPH,
    }

    selector = "h1, h2, h3, h4, h5, h6, p, table, pre, ul, ol, figcaption, caption, blockquote"
    for node in body.css(selector):
        tag = node.tag
        content = node.text(separator="\n" if tag in {"ul", "ol", "table"} else " ").strip()
        if not content:
            continue
        if tag and re.fullmatch(r"h[1-6]", tag):
            blocks.append(RawBlock(text=content, hint=BlockType.HEADING, heading_level=int(tag[1])))
        else:
            blocks.append(RawBlock(text=content, hint=tag_hints.get(tag or "", None)))
    return blocks


def parse_text(text: str) -> list[RawBlock]:
    return _group_lines([(line, None) for line in text.splitlines()])


# --------------------------------------------------------------------------- assembly


def _assemble_sections(raw_blocks: list[RawBlock], document_id: str) -> list[Section]:
    """Fold classified blocks into a section tree, tracking heading ancestry."""
    sections: list[Section] = []
    ancestry: list[tuple[int, str]] = []  # (level, title)
    in_references = False
    block_counter = 0

    current = Section(
        section_id=f"{document_id}_s0",
        title="",
        level=0,
        path=[],
        blocks=[],
    )

    def commit(section: Section) -> None:
        if section.blocks:
            sections.append(section)

    for raw in raw_blocks:
        if raw.hint is BlockType.HEADING:
            commit(current)
            level = raw.heading_level or 1
            while ancestry and ancestry[-1][0] >= level:
                ancestry.pop()
            path = [title for _, title in ancestry]
            ancestry.append((level, raw.text))
            in_references = raw.text.lower().strip().rstrip(":.") in {
                "references",
                "bibliography",
            }
            current = Section(
                section_id=f"{document_id}_s{len(sections) + 1}",
                title=raw.text,
                level=level,
                path=path,
                blocks=[],
            )
            continue

        block_type = raw.hint or _classify(raw.text, in_references=in_references)
        current.blocks.append(
            Block(
                block_id=f"{document_id}_b{block_counter}",
                block_type=block_type,
                text=raw.text,
                page_number=raw.page_number,
                token_count=count_tokens(raw.text),
            )
        )
        block_counter += 1

    commit(current)
    return sections


def _derive_title(sections: list[Section], fallback: str) -> str:
    # A document-title heading (H1) often carries no blocks of its own and is therefore
    # not emitted as a section — but it survives as the root of its descendants' path.
    for section in sections:
        if section.path:
            return section.path[0]

    titled = [section for section in sections if section.title]
    if titled:
        return min(titled, key=lambda section: section.level).title
    for section in sections:
        for block in section.blocks:
            if block.block_type is BlockType.PARAGRAPH:
                first_line = block.text.strip().splitlines()[0]
                if 3 < len(first_line) <= 200:
                    return first_line
    return fallback


def parse_document(
    data: bytes,
    *,
    source_uri: str,
    document_id: str | None = None,
    document_type: DocumentType | None = None,
    suffix: str | None = None,
) -> ParsedDocument:
    """Parse raw bytes into the normalized document shape.

    `suffix` overrides format detection; otherwise it is taken from `source_uri`.
    """
    resolved_suffix = (suffix or Path(source_uri).suffix).lower()
    digest = content_hash(data)
    resolved_id = document_id or derive_document_id(digest)  # namespace applied by caller
    page_count: int | None = None

    if resolved_suffix == ".pdf" or data[:5] == b"%PDF-":
        raw_blocks, page_count = parse_pdf(data)
    else:
        text = data.decode("utf-8", errors="replace")
        if resolved_suffix in {".md", ".markdown"}:
            raw_blocks = parse_markdown(text)
        elif resolved_suffix in {".html", ".htm"}:
            raw_blocks = parse_html(text)
        elif resolved_suffix in {".txt", ".text", ""}:
            raw_blocks = parse_text(text)
        else:
            raise UnsupportedDocumentError(
                f"No parser for '{resolved_suffix}' (source: {source_uri}). "
                "Supported: .pdf, .md, .html, .txt"
            )

    sections = _assemble_sections(raw_blocks, resolved_id)
    section_titles = [section.title for section in sections if section.title]
    has_code = any(
        block.block_type is BlockType.CODE for section in sections for block in section.blocks
    )

    return ParsedDocument(
        document_id=resolved_id,
        source_uri=source_uri,
        content_hash=digest,
        document_type=document_type
        or _infer_document_type(section_titles, resolved_suffix, has_code),
        title=_derive_title(sections, Path(source_uri).stem or "untitled"),
        sections=sections,
        page_count=page_count,
    )


def parse_path(path: Path, *, document_type: DocumentType | None = None) -> ParsedDocument:
    """Convenience wrapper for on-disk files."""
    data = path.read_bytes()
    return parse_document(
        data,
        source_uri=str(path),
        document_type=document_type,
        suffix=path.suffix.lower(),
    )
