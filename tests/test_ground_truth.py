"""The committed synthetic deals are internally consistent."""
from __future__ import annotations

import json
from datetime import date
from decimal import Decimal

import pandas as pd
import pytest

from basecheck.engine import compute, summary
from basecheck.pdftext import normalize, page_texts
from basecheck.schema import RuleSet
from conftest import DEALS_DIR

DEALS = ["deal_a", "deal_b", "deal_c"]


def load(deal: str):
    d = DEALS_DIR / deal
    gt = json.loads((d / "ground_truth.json").read_text(encoding="utf-8"))
    tape = pd.read_csv(d / "tape_canonical.csv")
    rules = RuleSet.model_validate_json((d / "rules.json").read_text(encoding="utf-8"))
    return d, gt, tape, rules


@pytest.mark.parametrize("deal", DEALS)
def test_ground_truth_reproduces_from_files(deal):
    _, gt, tape, rules = load(deal)
    cert = compute(tape, rules, date.fromisoformat(gt["as_of_date"]), Decimal(gt["outstanding_loans"])).certificate
    assert summary(cert) == gt["expected"]


@pytest.mark.parametrize("deal", DEALS)
def test_every_ground_truth_quote_is_on_its_page(deal):
    d, gt, _, _ = load(deal)
    pages = [normalize(t) for t in page_texts(d / "agreement.pdf")]
    assert 5 <= len(pages) <= 6
    for r in gt["expected_rules"]:
        assert normalize(r["source"]["quote"]) in pages[r["source"]["page"] - 1], r["id"]


def test_planted_edge_cases_fire():
    _, gt_a, tape, _ = load("deal_a")
    shares = tape.groupby("obligor_id").balance.sum() / tape.balance.sum()
    assert 0.135 < shares["OBL-0001"] < 0.145  # the ~14% obligor
    assert Decimal(gt_a["concentration_by_rule"]["conc_obligor"]) > 0
    for deal in DEALS:
        _, gt, _, _ = load(deal)
        assert Decimal(gt["ineligibles_by_rule"]["cross_age"]) > 0
    _, gt_b, _, _ = load("deal_b")
    assert gt_b["expected"]["available_borrowing_base"] == "12000000.00"  # facility limit binds
    _, gt_c, _, _ = load("deal_c")
    assert gt_c["expected"]["deficiency"] is True
    c_conc = next(r for r in gt_c["expected_rules"] if r["type"] == "concentration_cap")
    assert c_conc["max_pct"] == "0.08" and "Amendment" in c_conc["source"]["section"]
