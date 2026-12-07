from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DEALS_DIR = ROOT / "data_gen" / "deals"
AS_OF = date(2026, 11, 30)

SRC = {"page": 1, "section": "Section 1.01", "quote": "a verbatim quote from the agreement"}


def rule(**kw) -> dict:
    """Build a rule dict with a dummy citation."""
    return {"source": SRC, **kw}


def tiny_tape(rows: list[tuple]) -> pd.DataFrame:
    """rows: (receivable_id, obligor_id, balance, dpd[, country, affiliate, government])"""
    out = []
    for r in rows:
        rid, oid, bal, dpd, *rest = r
        country, aff, gov = (rest + ["US", False, False][len(rest):])[:3]
        out.append(
            {
                "receivable_id": rid,
                "obligor_id": oid,
                "obligor_name": f"Obligor {oid}",
                "balance": bal,
                "days_past_due": dpd,
                "obligor_country": country,
                "is_affiliate": aff,
                "is_government": gov,
            }
        )
    return pd.DataFrame(out)


@pytest.fixture
def as_of() -> date:
    return AS_OF
