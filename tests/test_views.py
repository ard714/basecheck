from __future__ import annotations

import pandas as pd
import pytest

from basecheck.engine import compute
from basecheck.extract import load_rules
from basecheck.views import line_items, waterfall_steps
from conftest import AS_OF, DEALS_DIR


@pytest.mark.parametrize("deal,outstanding", [("deal_a", 15e6), ("deal_b", 11.5e6), ("deal_c", 21.5e6), ("deal_c", 0)])
def test_waterfall_reconciles_to_certificate(deal, outstanding):
    tape = pd.read_csv(DEALS_DIR / deal / "tape_canonical.csv")
    c = compute(tape, load_rules(DEALS_DIR / deal / "rules.json"), AS_OF, outstanding).certificate
    w = waterfall_steps(c)
    # every floating bar starts where the previous bar ended
    for prev, cur in zip(w.itertuples(), w.iloc[1:].itertuples()):
        if cur.kind == "Deduction":
            assert cur.start == pytest.approx(prev.end)
    totals = dict(zip(w.step, w.end))
    assert totals["Eligible pool"] == pytest.approx(float(c.eligible_pool))
    assert totals["Borrowing base"] == pytest.approx(float(c.borrowing_base))
    assert w.iloc[-1].end == pytest.approx(float(c.availability))
    assert (w.iloc[-1].kind == "Shortfall") is (c.availability < 0)
    # subtotals equal the running sum of deductions (no hidden plugs)
    nets = w[w.kind == "Deduction"].amount.sum()
    assert float(c.gross_pool) + nets == pytest.approx(float(c.availability), abs=0.005)


def test_line_items_carry_citations():
    tape = pd.read_csv(DEALS_DIR / "deal_c" / "tape_canonical.csv")
    c = compute(tape, load_rules(DEALS_DIR / "deal_c" / "rules.json"), AS_OF, 0).certificate
    li = line_items(c)
    conc = li[li.rule_id == "conc_obligor"].iloc[0]
    assert conc.page == 6 and "eight percent (8%)" in conc.quote
    assert li.iloc[-1].line == "Availability"
