"""Citation verification: every rule's quote must really be in the PDF.

For each rule, ``source.quote`` is fuzzy-matched (rapidfuzz ``partial_ratio``,
case-insensitive, whitespace-normalised) against the text of ``source.page``,
then the pages either side. A rule is VERIFIED when:

1. the best alignment scores >= ``threshold`` (default 90), and
2. every number in the quote (digits, e.g. "90", "25,000,000", "12.5") also
   appears in the matched span of the PDF text.

An elided quote ("aggregate principal amount ... not to exceed ...") is
checked piece by piece: every piece must clear both checks, in order, on the
same page, and be at least 8 characters long.

Check 2 matters: a quote whose number was altered ("eighty-five percent (85%)"
-> "ninety-five percent (95%)") can still score above 90, but its digits are
not in the source text.

Unverified rules are excluded from computation by default.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz

from .pdftext import normalize, page_texts
from .schema import RuleSet

VERIFIED = "VERIFIED"
UNVERIFIED = "UNVERIFIED"

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(s: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUM.findall(s)}


@dataclass
class Verification:
    rule_id: str
    status: str
    score: float
    cited_page: int
    matched_page: int | None  # page where the best match was found
    start: int | None = None  # span in normalize(page text) of matched_page
    end: int | None = None
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.status == VERIFIED


_ELLIPSIS = re.compile(r"\s*(?:\.\s*\.\s*\.|…)\s*")
MIN_SEGMENT = 8


def _match_span(q: str, text: str) -> tuple[float, int, int, set[str]] | None:
    """Best alignment of one contiguous span: (score, start, end, numbers missing)."""
    idx = text.find(q)
    if idx >= 0:
        score, start, end = 100.0, idx, idx + len(q)
    else:
        al = fuzz.partial_ratio_alignment(q, text)
        if al is None:
            return None
        score, start, end = al.score, al.dest_start, al.dest_end
    return score, start, end, _numbers(q) - _numbers(text[max(0, start - 5) : end + 5])


def _match_on_page(q: str, text: str) -> tuple[float, int, int, set[str], int] | None:
    """Match a quote on one page. An elided quote ("a ... b") must match piece by
    piece, in order; its score is the weakest piece's. Returns (..., n_pieces)."""
    pieces = [s for s in _ELLIPSIS.split(q) if s.strip(" .")]
    if len(pieces) < 2:
        m = _match_span(q, text)
        return None if m is None else (*m, 1)
    if any(len(s) < MIN_SEGMENT for s in pieces):
        return (0.0, 0, 0, set(), len(pieces))  # fragments too short to prove anything
    pos, scores, missing, first = 0, [], set(), None
    for s in pieces:
        m = _match_span(s, text[pos:])
        if m is None:
            return None
        score, start, end, miss = m
        scores.append(score)
        missing |= miss
        first = pos + start if first is None else first
        pos += end
    return min(scores), first, pos, missing, len(pieces)


def match_quote(quote: str, pages: list[str], page: int, threshold: float = 90.0, window: int = 1) -> Verification:
    """Find ``quote`` on ``page`` (1-indexed), else within +/- ``window`` pages."""
    q = normalize(quote).lower()
    norm = [normalize(p) for p in pages]
    candidates = [page] + [p for d in range(1, window + 1) for p in (page - d, page + d)]
    best: Verification | None = None
    for p in candidates:
        if not 1 <= p <= len(norm):
            continue
        text = norm[p - 1].lower()
        m = _match_on_page(q, text)
        if m is None:
            continue
        score, start, end, missing, n_pieces = m
        ok = score >= threshold and not missing
        reason = ""
        if score < threshold:
            reason = f"best match {score:.0f} < {threshold:.0f}"
            if n_pieces > 1:
                reason += f" (elided quote, {n_pieces} pieces; each must be verbatim, in order, >= {MIN_SEGMENT} chars)"
        elif missing:
            reason = f"numbers not in source text: {sorted(missing)}"
        elif p != page:
            reason = f"found on page {p}, cited page {page}"
        elif n_pieces > 1:
            reason = f"elided quote: {n_pieces} pieces matched in order"
        v = Verification("", VERIFIED if ok else UNVERIFIED, round(score, 1), page, p, start, end, reason)
        if ok and p == page:
            return v
        if best is None or (v.ok, v.score) > (best.ok, best.score):
            best = v
    if best is None:
        return Verification("", UNVERIFIED, 0.0, page, None, reason=f"page {page} does not exist")
    if not best.ok:
        best.matched_page = best.matched_page if best.score >= 60 else None
    return best


def verify_rules(rules: RuleSet, pdf: str | Path | bytes | list[str], threshold: float = 90.0) -> dict[str, Verification]:
    pages = pdf if isinstance(pdf, list) else page_texts(pdf)
    out = {}
    for r in rules.rules:
        v = match_quote(r.source.quote, pages, r.source.page, threshold)
        v.rule_id = r.id
        out[r.id] = v
    return out


def verified_only(rules: RuleSet, results: dict[str, Verification]) -> RuleSet:
    """The rule set restricted to verified rules (what the engine computes on)."""
    return RuleSet(deal_name=rules.deal_name, rules=[r for r in rules.rules if results[r.id].ok])


def highlight(page_text: str, v: Verification, open_tag: str = "<mark>", close_tag: str = "</mark>") -> str:
    """HTML-escaped, normalised page text with the matched span wrapped in tags."""
    text = normalize(page_text)
    if v.start is None or v.end is None:
        return html.escape(text)
    a, b, c = text[: v.start], text[v.start : v.end], text[v.end :]
    return html.escape(a) + open_tag + html.escape(b) + close_tag + html.escape(c)
