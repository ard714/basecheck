"""Tape ingestion: raw CSV/XLSX -> canonical DataFrame.

Pipeline::

    load_raw()        read every cell as text, find the header row, drop blank rows
    map_headers()     source header -> canonical field (LLM, with a deterministic
                      fuzzy fallback when no LLM is configured)
    normalize()       parse money / dates / booleans / countries deterministically

The LLM only proposes the header mapping. Every value is parsed by plain code,
and unparseable values are reported, never guessed.
"""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from rapidfuzz import fuzz

from .llm import LLM, LLMError, Usage
from .schema import CANONICAL_FIELDS, DERIVABLE_FIELDS, REQUIRED_FIELDS

IGNORE = "__ignore__"

FIELD_HINTS: dict[str, str] = {
    "receivable_id": "unique id of the receivable / invoice",
    "obligor_id": "id / account code of the customer (obligor, debtor) who owes the receivable",
    "obligor_name": "name of the customer / debtor",
    "balance": "outstanding balance in USD",
    "invoice_date": "date the invoice was issued",
    "due_date": "date payment is due (maturity)",
    "days_past_due": "days past due / days late (integer)",
    "obligor_country": "country of the obligor",
    "is_affiliate": "whether the obligor is an affiliate / related party / intercompany",
    "is_government": "whether the obligor is a government / public-sector entity",
}

# Deterministic fallback vocabulary (used only when no LLM is configured).
SYNONYMS: dict[str, list[str]] = {
    "receivable_id": ["receivable id", "invoice #", "invoice no", "invoice number", "inv no", "ref", "receivable ref", "document number", "doc no"],
    "obligor_id": ["obligor id", "customer id", "debtor code", "acct", "account", "customer number", "cust id", "debtor id", "client id"],
    "obligor_name": ["obligor name", "customer name", "debtor", "name", "customer", "client name", "debtor name"],
    "balance": ["balance", "outstanding bal.", "outstanding balance", "balance usd", "amt", "amount", "open amount", "os balance"],
    "invoice_date": ["invoice date", "inv date", "invoice dt", "issued", "issue date", "doc date"],
    "due_date": ["due date", "due", "maturity dt", "maturity date", "due dt"],
    "days_past_due": ["days past due", "dpd", "days late", "days overdue", "age days"],
    "obligor_country": ["country", "ctry", "cty", "country code", "obligor country", "domicile"],
    "is_affiliate": ["affiliate", "affiliate?", "related party", "interco", "intercompany", "is affiliate"],
    "is_government": ["government", "govt entity", "gov", "public sector", "is government", "governmental"],
}


class HeaderMapping(BaseModel):
    source: str
    target: str  # canonical field or IGNORE
    confidence: float = Field(ge=0, le=1)
    method: str = "llm"  # llm | fuzzy | manual


@dataclass
class RawTape:
    df: pd.DataFrame  # all cells as str (or None); columns = source headers
    header_row: int  # 0-indexed row in the original file
    skipped_rows: int


@dataclass
class IngestResult:
    tape: pd.DataFrame
    mapping: list[HeaderMapping]
    warnings: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


class IngestError(ValueError):
    pass


# --------------------------------------------------------------------------
# Raw loading
# --------------------------------------------------------------------------


def _cell(v) -> str | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if isinstance(v, (datetime, pd.Timestamp)):
        return v.date().isoformat() if (v.hour, v.minute, v.second) == (0, 0, 0) else v.isoformat()
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, float) and v.is_integer():
        return str(int(v)) if abs(v) < 1e15 else repr(v)
    s = str(v).strip()
    return s or None


def load_raw(source: str | Path | bytes, filename: str | None = None) -> RawTape:
    """Read a CSV/XLSX tape, locate the header row and drop blank rows."""
    name = (filename or (str(source) if not isinstance(source, bytes) else "")).lower()
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        grid = pd.read_excel(io.BytesIO(data), header=None, dtype=object)
    else:
        text = data.decode("utf-8-sig", errors="replace")
        grid = pd.read_csv(io.StringIO(text), header=None, dtype=str, keep_default_na=False, skip_blank_lines=False)
    grid = grid.map(_cell)
    grid = grid.dropna(how="all").dropna(axis=1, how="all")
    if grid.empty:
        raise IngestError("tape is empty")

    # Header = first row (within the top 25) that is as wide as the widest row
    # and whose cells are all non-numeric text. Title rows have 1-2 cells.
    head = grid.head(25)
    counts = head.notna().sum(axis=1)
    widest = counts.max()
    header_idx = None
    for idx, n in counts.items():
        cells = [c for c in head.loc[idx] if c is not None]
        if n >= max(2, 0.8 * widest) and not any(_looks_numeric(c) for c in cells):
            header_idx = idx
            break
    if header_idx is None:
        raise IngestError("could not find a header row")

    pos = grid.index.get_loc(header_idx)
    headers = [h if h is not None else f"column_{i + 1}" for i, h in enumerate(grid.iloc[pos])]
    df = grid.iloc[pos + 1 :].copy()
    df.columns = _dedupe(headers)
    df = df.dropna(how="all").reset_index(drop=True)
    return RawTape(df=df, header_row=int(header_idx), skipped_rows=pos)


def _looks_numeric(s: str) -> bool:
    return bool(re.fullmatch(r"[\s$(\-]*[\d,]+(\.\d+)?\)?", s))


def _dedupe(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        k = seen.get(n, 0)
        out.append(n if k == 0 else f"{n}.{k}")
        seen[n] = k + 1
    return out


# --------------------------------------------------------------------------
# Header mapping
# --------------------------------------------------------------------------

MAPPING_SYSTEM = """You map the column headers of a receivables tape (a loan/invoice-level \
spreadsheet sent by a borrower) to a canonical schema. You never transform data; you only \
say which source column holds which canonical field.

Rules:
- Each canonical field may be used by at most one source column.
- Use "__ignore__" for columns that match no canonical field.
- Judge by both the header text and the sample values.
- confidence is your probability (0-1) that the mapping is correct."""


def _mapping_schema(headers: list[str]) -> dict:
    targets = list(CANONICAL_FIELDS) + [IGNORE]
    return {
        "type": "object",
        "properties": {
            "mappings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "string", "enum": headers},
                        "target": {"type": "string", "enum": targets},
                        "confidence": {"type": "number"},
                    },
                    "required": ["source", "target", "confidence"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["mappings"],
        "additionalProperties": False,
    }


def _mapping_prompt(raw: RawTape, n_samples: int = 5) -> str:
    cols = []
    for h in raw.df.columns:
        vals = [v for v in raw.df[h].dropna().unique()[:n_samples]]
        cols.append({"header": h, "samples": vals})
    fields = "\n".join(f"- {k}: {v}" for k, v in FIELD_HINTS.items())
    return (
        f"Canonical fields:\n{fields}\n\nSource columns (header + sample values):\n"
        f"{json.dumps(cols, indent=1, default=str)}\n\nReturn one mapping per source column."
    )


def validate_mapping(data: dict, headers: list[str], method: str = "llm") -> list[HeaderMapping]:
    """Validate an LLM mapping; raise ValueError with a fixable message."""
    try:
        items = [HeaderMapping(**m, method=method) for m in data["mappings"]]
    except (KeyError, TypeError, ValidationError) as e:
        raise ValueError(f"malformed mapping: {e}") from e
    errors = []
    by_source = {m.source: m for m in items}
    unknown = [m.source for m in items if m.source not in headers]
    if unknown:
        errors.append(f"unknown source columns: {unknown}")
    missing = [h for h in headers if h not in by_source]
    if missing:
        errors.append(f"no mapping given for source columns: {missing}")
    bad_targets = [m.target for m in items if m.target not in CANONICAL_FIELDS and m.target != IGNORE]
    if bad_targets:
        errors.append(f"unknown targets: {bad_targets}")
    targets = [m.target for m in items if m.target != IGNORE]
    dupes = sorted({t for t in targets if targets.count(t) > 1})
    if dupes:
        errors.append(f"canonical fields mapped more than once: {dupes}")
    if errors:
        raise ValueError("; ".join(errors))
    return [by_source[h] for h in headers]


def fuzzy_map_headers(headers: list[str]) -> list[HeaderMapping]:
    """Deterministic fallback: best synonym match per header, greedy by score."""
    norm = lambda s: re.sub(r"[_\s]+", " ", s.lower()).strip()  # noqa: E731
    cands = []
    for h in headers:
        for target, syns in SYNONYMS.items():
            score = max(fuzz.ratio(norm(h), s) for s in syns)
            cands.append((score, h, target))
    cands.sort(key=lambda c: (-c[0], headers.index(c[1]), c[2]))
    chosen: dict[str, HeaderMapping] = {}
    used: set[str] = set()
    for score, h, target in cands:
        if h in chosen or target in used or score < 80:
            continue
        chosen[h] = HeaderMapping(source=h, target=target, confidence=round(score / 100, 2), method="fuzzy")
        used.add(target)
    return [chosen.get(h, HeaderMapping(source=h, target=IGNORE, confidence=0.0, method="fuzzy")) for h in headers]


def map_headers(raw: RawTape, llm: LLM | None = None, usage: Usage | None = None) -> list[HeaderMapping]:
    """Map headers with the LLM (one retry on invalid output), else fuzzy."""
    headers = list(raw.df.columns)
    if llm is None:
        return fuzzy_map_headers(headers)
    usage = usage if usage is not None else Usage()
    prompt = _mapping_prompt(raw)
    schema = _mapping_schema(headers)
    last_err = None
    for attempt in range(2):
        user = prompt if attempt == 0 else f"{prompt}\n\nYour previous answer was invalid: {last_err}\nFix it."
        try:
            resp = llm.complete_json(MAPPING_SYSTEM, user, schema, max_tokens=4000)
        except LLMError as e:
            last_err = str(e)
            continue
        usage.add(resp)
        try:
            return validate_mapping(resp.data, headers)
        except ValueError as e:
            last_err = str(e)
    raise IngestError(f"header mapping failed after retry: {last_err}")


# --------------------------------------------------------------------------
# Value normalisation
# --------------------------------------------------------------------------

_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_COUNTRY_NAMES = {
    "UNITED STATES": "US", "USA": "US", "U.S.": "US", "U.S.A.": "US", "CANADA": "CA", "MEXICO": "MX",
    "UNITED KINGDOM": "GB", "UK": "GB", "GERMANY": "DE", "BRAZIL": "BR", "CHINA": "CN", "INDIA": "IN", "FRANCE": "FR",
}
_TRUE = {"y", "yes", "true", "t", "1", "x"}
_FALSE = {"n", "no", "false", "f", "0", ""}


def parse_money(s: str | None) -> float | None:
    if s is None:
        return None
    t = s.strip().replace("$", "").replace(",", "").replace("USD", "").strip()
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()").strip()
    if t.startswith("-"):
        neg, t = True, t[1:]
    try:
        v = float(t)
    except ValueError:
        return None
    return -v if neg else v


def parse_date(s: str | None) -> date | None:
    """ISO, US M/D/Y, D-Mon-Y, Mon D Y, or an Excel serial. Slash dates are US."""
    if s is None:
        return None
    s = s.strip()
    try:
        if m := re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})(?:[T ].*)?", s):
            return date(int(m[1]), int(m[2]), int(m[3]))
        if m := re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})", s):
            y = int(m[3]) + (2000 if len(m[3]) == 2 else 0)
            return date(y, int(m[1]), int(m[2]))
        if m := re.fullmatch(r"(\d{1,2})[-\s]([A-Za-z]{3})[A-Za-z]*[-\s,]+(\d{4})", s):
            return date(int(m[3]), _MONTHS[m[2].lower()], int(m[1]))
        if m := re.fullmatch(r"([A-Za-z]{3})[A-Za-z]*\.?\s+(\d{1,2}),?\s+(\d{4})", s):
            return date(int(m[3]), _MONTHS[m[1].lower()], int(m[2]))
        if re.fullmatch(r"\d{5}", s):  # Excel serial date
            return date(1899, 12, 30) + timedelta(days=int(s))
    except (ValueError, KeyError):
        return None
    return None


def parse_bool(s: str | None) -> bool | None:
    if s is None:
        return False
    t = s.strip().lower()
    if t in _TRUE:
        return True
    if t in _FALSE:
        return False
    return None


def parse_country(s: str | None) -> str | None:
    if s is None:
        return None
    t = s.strip().upper()
    if len(t) == 2 and t.isalpha():
        return t
    return _COUNTRY_NAMES.get(t)


def parse_int(s: str | None) -> int | None:
    v = parse_money(s)
    return int(v) if v is not None and float(v).is_integer() else None


_PARSERS = {
    "money": parse_money,
    "date": parse_date,
    "bool": parse_bool,
    "int": parse_int,
    "str": lambda s: s.strip() if s is not None else None,
}


def normalize(raw: RawTape, mapping: list[HeaderMapping], as_of_date: date | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Apply a header mapping and parse every value. Returns (tape, warnings)."""
    warnings: list[str] = []
    cols = {m.target: m.source for m in mapping if m.target != IGNORE}
    missing = [f for f in REQUIRED_FIELDS if f not in cols]
    if missing:
        raise IngestError(f"no column mapped to required field(s): {missing}")
    out = pd.DataFrame(index=raw.df.index)
    for target, kind in CANONICAL_FIELDS.items():
        if target not in cols:
            continue
        src = raw.df[cols[target]]
        parser = parse_country if target == "obligor_country" else _PARSERS[kind]
        parsed = src.map(lambda v, f=parser: f(None if pd.isna(v) else v)).astype(object)
        bad = parsed.isna() & src.notna()
        if kind == "bool":
            bad = parsed.isna()
        if bad.any():
            examples = src[bad].head(3).tolist()
            warnings.append(f"{target} ({cols[target]!r}): {int(bad.sum())} unparseable value(s), e.g. {examples}")
        out[target] = parsed

    # Drop footer / subtotal rows: no receivable id or no balance.
    junk = out["receivable_id"].isna() | out["balance"].isna()
    if junk.any():
        warnings.append(f"dropped {int(junk.sum())} row(s) with no receivable_id or balance (totals/footers)")
        out = out[~junk]
    for c in ("invoice_date", "due_date"):
        if c in out.columns:
            out[c] = pd.to_datetime(out[c])
    if "days_past_due" in out.columns:
        out["days_past_due"] = out["days_past_due"].astype("Int64")
    for c in ("is_affiliate", "is_government"):
        if c in out.columns:
            out[c] = out[c].fillna(False).astype(bool)
    for f in DERIVABLE_FIELDS:
        if f not in out.columns:
            if "due_date" in out.columns and as_of_date is not None:
                warnings.append(f"{f} not on tape: derived from due_date and as-of date {as_of_date.isoformat()}")
            else:
                warnings.append(f"{f} not on tape and cannot be derived (need due_date + as-of date)")
    dupes = out["receivable_id"][out["receivable_id"].duplicated()].unique().tolist()
    if dupes:
        warnings.append(f"duplicate receivable_id(s): {dupes[:5]}")
    return out.reset_index(drop=True), warnings


def ingest(
    source: str | Path | bytes,
    filename: str | None = None,
    llm: LLM | None = None,
    as_of_date: date | None = None,
    mapping: list[HeaderMapping] | None = None,
) -> IngestResult:
    raw = load_raw(source, filename)
    usage = Usage()
    mapping = mapping or map_headers(raw, llm, usage)
    tape, warnings = normalize(raw, mapping, as_of_date)
    if raw.skipped_rows:
        warnings.insert(0, f"skipped {raw.skipped_rows} title row(s) above the header")
    return IngestResult(tape=tape, mapping=mapping, warnings=warnings, usage=usage)
