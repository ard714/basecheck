from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest

from basecheck.engine import compute, summary
from basecheck.extract import load_rules
from basecheck.ingest import (
    IGNORE,
    IngestError,
    fuzzy_map_headers,
    ingest,
    load_raw,
    map_headers,
    parse_bool,
    parse_date,
    parse_money,
)
from basecheck.llm import ScriptedLLM
from conftest import AS_OF, DEALS_DIR

DEALS = ["deal_a", "deal_b", "deal_c"]


def gt(deal):
    return json.loads((DEALS_DIR / deal / "ground_truth.json").read_text(encoding="utf-8"))


def llm_answer(mapping: dict[str, str]) -> dict:
    return {"mappings": [{"source": s, "target": t, "confidence": 0.95} for s, t in mapping.items()]}


@pytest.mark.parametrize("deal", DEALS)
def test_header_mapping_with_mocked_llm(deal):
    g = gt(deal)
    llm = ScriptedLLM([llm_answer(g["header_mapping"])])
    raw = load_raw(DEALS_DIR / deal / g["tape_file"])
    mapping = map_headers(raw, llm)
    assert {m.source: m.target for m in mapping} == g["header_mapping"]
    assert all(m.method == "llm" for m in mapping)
    # The prompt shows the model headers and sample values, and the schema
    # restricts sources to the real headers.
    call = llm.calls[0]
    assert all(h in call["user"] for h in g["header_mapping"])
    src_enum = call["schema"]["properties"]["mappings"]["items"]["properties"]["source"]["enum"]
    assert src_enum == list(raw.df.columns)


@pytest.mark.parametrize("deal", DEALS)
def test_messy_tape_ingests_to_canonical(deal):
    g = gt(deal)
    llm = ScriptedLLM([llm_answer(g["header_mapping"])])
    res = ingest(DEALS_DIR / deal / g["tape_file"], llm=llm, as_of_date=AS_OF)
    canon = pd.read_csv(DEALS_DIR / deal / "tape_canonical.csv")
    assert len(res.tape) == len(canon) == 2000  # title + trailing blank rows dropped
    t = res.tape.set_index("receivable_id").sort_index()
    c = canon.set_index("receivable_id").sort_index()
    assert (t["balance"].round(2) == c["balance"]).all()
    assert (t["due_date"] == pd.to_datetime(c["due_date"])).all()
    assert (t["is_affiliate"] == c["is_affiliate"]).all()
    assert (t["obligor_country"] == c["obligor_country"]).all()
    # ...and computes the same borrowing base as the ground truth.
    rules = load_rules(DEALS_DIR / deal / "rules.json")
    cert = compute(res.tape, rules, AS_OF, g["outstanding_loans"]).certificate
    assert summary(cert) == g["expected"]


def test_invalid_llm_mapping_is_retried_once():
    g = gt("deal_a")
    bad = llm_answer({**g["header_mapping"], "Customer Name": "obligor_id"})  # obligor_id used twice
    good = llm_answer(g["header_mapping"])
    llm = ScriptedLLM([bad, good])
    mapping = map_headers(load_raw(DEALS_DIR / "deal_a" / "tape.csv"), llm)
    assert {m.source: m.target for m in mapping} == g["header_mapping"]
    assert len(llm.calls) == 2
    assert "mapped more than once" in llm.calls[1]["user"]


def test_mapping_fails_after_second_invalid_answer():
    bad = {"mappings": [{"source": "Invoice #", "target": "receivable_id", "confidence": 0.9}]}  # incomplete
    with pytest.raises(IngestError, match="after retry"):
        map_headers(load_raw(DEALS_DIR / "deal_a" / "tape.csv"), ScriptedLLM([bad, bad]))


@pytest.mark.parametrize("deal", DEALS)
def test_fuzzy_fallback_maps_demo_tapes(deal):
    g = gt(deal)
    raw = load_raw(DEALS_DIR / deal / g["tape_file"])
    mapping = fuzzy_map_headers(list(raw.df.columns))
    assert {m.source: m.target for m in mapping} == g["header_mapping"]


def test_unknown_columns_are_ignored_by_fuzzy():
    m = fuzzy_map_headers(["Invoice #", "Sales Rep", "Outstanding Bal.", "Customer ID"])
    assert [x.target for x in m] == ["receivable_id", IGNORE, "balance", "obligor_id"]


def test_missing_required_field_is_an_error(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("Invoice #,Customer ID\nI1,C1\n", encoding="utf-8")
    with pytest.raises(IngestError, match="balance"):
        ingest(p)


def test_footer_total_row_dropped(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text(
        "My Tape,,\nInvoice #,Customer ID,Amount\nI1,C1,\"$1,000.00\"\nI2,C2,500\n,TOTAL,\"$1,500.00\"\n,,\n",
        encoding="utf-8",
    )
    res = ingest(p)
    assert res.tape.receivable_id.tolist() == ["I1", "I2"]
    assert any("dropped 1 row" in w for w in res.warnings)


@pytest.mark.parametrize(
    "s,expected",
    [("$1,234.56", 1234.56), ("(1,000.00)", -1000.0), ("-5", -5.0), ("1234", 1234.0), ("USD 10", 10.0), ("n/a", None)],
)
def test_parse_money(s, expected):
    assert parse_money(s) == expected


@pytest.mark.parametrize(
    "s,expected",
    [
        ("2026-03-04", date(2026, 3, 4)),
        ("03/04/2026", date(2026, 3, 4)),  # slash dates are US M/D/Y
        ("04-Mar-2026", date(2026, 3, 4)),
        ("Mar 4, 2026", date(2026, 3, 4)),
        ("46085", date(2026, 3, 4)),  # Excel serial
        ("2026-13-01", None),
        ("soon", None),
    ],
)
def test_parse_date(s, expected):
    assert parse_date(s) == expected


@pytest.mark.parametrize("s,expected", [("Y", True), ("No", False), ("TRUE", True), ("0", False), (None, False), ("maybe", None)])
def test_parse_bool(s, expected):
    assert parse_bool(s) is expected
