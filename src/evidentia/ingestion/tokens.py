"""Token counting and sentence segmentation.

`cl100k_base` is the encoding used by `text-embedding-3-*`, so counts here match what
the embedding provider actually bills and truncates on.
"""

from __future__ import annotations

import functools
import re

import tiktoken

_ENCODING_NAME = "cl100k_base"

#: Sentence terminator followed by whitespace and a capital/quote/digit. Decimals such
#: as "82.4" are safe here because the pattern requires whitespace after the period.
_BOUNDARY = re.compile(r"""(?<=[.!?])["')\]]*\s+(?=["'(\[]*[A-Z0-9])""")

#: Abbreviations that end in a period but do not end a sentence. Segments ending in one
#: of these are merged back into the following segment.
_ABBREVIATIONS = (
    "e.g",
    "i.e",
    "cf",
    "et al",
    "al",
    "vs",
    "Fig",
    "Figs",
    "Eq",
    "Eqs",
    "Sec",
    "Secs",
    "Tab",
    "Ref",
    "Refs",
    "approx",
    "Dr",
    "Prof",
    "Mr",
    "Ms",
    "No",
    "pp",
    "Vol",
    "Inc",
)
_ABBREV_END = re.compile(
    r"(?:^|\s)(?:" + "|".join(re.escape(a) for a in _ABBREVIATIONS) + r")\.$",
    re.IGNORECASE,
)
#: A single capital letter plus period, i.e. an initial such as "J." in "J. Doe".
_INITIAL_END = re.compile(r"(?:^|\s)[A-Z]\.$")


def _ends_mid_sentence(segment: str) -> bool:
    stripped = segment.rstrip()
    return bool(_ABBREV_END.search(stripped) or _INITIAL_END.search(stripped))


@functools.lru_cache(maxsize=1)
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(_ENCODING_NAME)


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_encoding().encode(text, disallowed_special=()))


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Hard-truncate text to a token ceiling. Used only for provider input limits."""
    if max_tokens <= 0:
        return ""
    encoding = _encoding()
    tokens = encoding.encode(text, disallowed_special=())
    if len(tokens) <= max_tokens:
        return text
    return encoding.decode(tokens[:max_tokens])


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences.

    Deliberately regex-based: no model download, deterministic across runs, and good
    enough for evidence spans, which are re-verified against the source chunk anyway.
    """
    stripped = text.strip()
    if not stripped:
        return []

    segments = [part.strip() for part in _BOUNDARY.split(stripped) if part.strip()]

    sentences: list[str] = []
    buffer = ""
    for segment in segments:
        buffer = f"{buffer} {segment}" if buffer else segment
        if not _ends_mid_sentence(buffer):
            sentences.append(buffer)
            buffer = ""
    if buffer:
        sentences.append(buffer)
    return sentences
