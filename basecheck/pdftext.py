"""PDF text extraction + normalisation shared by extraction and verification."""
from __future__ import annotations

import io
import re
from functools import lru_cache
from pathlib import Path

import pdfplumber

_QUOTES = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "–": "-",
        "—": "-",
        " ": " ",
    }
)


def normalize(text: str) -> str:
    """Collapse whitespace and straighten typographic quotes/dashes."""
    text = text.translate(_QUOTES)
    text = re.sub(r"-\n(?=[a-z])", "", text)  # de-hyphenate line-broken words
    return re.sub(r"\s+", " ", text).strip()


def page_texts(pdf: str | Path | bytes) -> list[str]:
    """Raw text of each page (index 0 = page 1)."""
    data = bytes(pdf) if isinstance(pdf, (bytes, bytearray)) else Path(pdf).read_bytes()
    return list(_page_texts_bytes(data))


@lru_cache(maxsize=16)
def _page_texts_bytes(data: bytes) -> tuple[str, ...]:
    with pdfplumber.open(io.BytesIO(data)) as doc:
        return tuple((p.extract_text() or "") for p in doc.pages)
