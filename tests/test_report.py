from __future__ import annotations

import io
from decimal import Decimal

import pandas as pd
import pdfplumber
import pytest
from openpyxl import load_workbook

from basecheck.engine import compute
from basecheck.extract import load_rules
from basecheck.report import certificate_pdf, certificate_xlsx
from basecheck.schema import RuleSet
from basecheck.verify import verify_rules
from conftest import AS_OF, DEALS_DIR


@pytest.fixture(scope="module")
def deal_c():
    d = DEALS_DIR / "deal_c"
    rules = load_rules(d / "rules.json")
    res = compute(pd.read_csv(d / "tape_canonical.csv"), rules, AS_OF, 21_500_000)
    return res, rules, verify_rules(rules, d / "agreement.pdf")


def test_pdf_is_deterministic_and_complete(deal_c):
    res, rules, checks = deal_c
    a = certificate_pdf(res, rules, checks)
    assert a == certificate_pdf(res, rules, checks)  # byte-identical
    with pdfplumber.open(io.BytesIO(a)) as doc:
        text = " ".join(p.extract_text() for p in doc.pages)
    assert "Borrowing Base Certificate" in text
    assert "BORROWING BASE DEFICIENCY" in text
    assert "$20,832,068.93" in text  # borrowing base
    assert "-$667,931.07" in text  # availability
    assert 'replacing them with the words "eight percent (8%)"' in " ".join(text.split())


def test_pdf_lists_analyst_overrides(deal_c):
    res, rules, checks = deal_c
    data = rules.model_dump()
    for r in data["rules"]:
        if r["type"] == "concentration_cap":
            r["max_pct"] = Decimal("0.15")
    edited = RuleSet.model_validate(data)
    res2 = compute(pd.read_csv(DEALS_DIR / "deal_c" / "tape_canonical.csv"), edited, AS_OF, 21_500_000)
    with pdfplumber.open(io.BytesIO(certificate_pdf(res2, edited, checks, original_rules=rules))) as doc:
        text = " ".join(p.extract_text() for p in doc.pages)
    assert "Override: conc_obligor" in text and "8%" in text and "15%" in text


def test_xlsx_sheets_reconcile(deal_c):
    res, rules, checks = deal_c
    wb = load_workbook(io.BytesIO(certificate_xlsx(res, rules, checks)))
    assert wb.sheetnames == ["Certificate", "Rules", "Audit"]
    lines = {r[0]: r[2] for r in wb["Certificate"].iter_rows(values_only=True) if r and len(r) > 2}
    assert lines["Borrowing base"] == pytest.approx(20832068.93)
    audit = list(wb["Audit"].iter_rows(min_row=2, values_only=True))
    assert len(audit) == len(res.audit)
    excluded = sum(r[4] for r in audit)
    c = res.certificate
    assert excluded == pytest.approx(float(c.total_ineligible + c.total_concentration_excess))
    assert len(list(wb["Rules"].iter_rows(min_row=2))) == len(rules.rules)
