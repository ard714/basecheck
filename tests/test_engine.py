from __future__ import annotations

from decimal import Decimal as D

import pandas as pd
import pytest
from pydantic import ValidationError

from basecheck.engine import EngineError, cents, compute
from basecheck.schema import RuleSet
from conftest import rule, tiny_tape

AR_100 = rule(id="ar", type="advance_rate", value="1.0")


def rs(*rules) -> RuleSet:
    return RuleSet.model_validate({"deal_name": "test", "rules": list(rules)})


def excluded_ids(result, rule_id=None) -> set[str]:
    a = result.audit
    a = a[a.is_primary & (a.receivable_id != "")]
    if rule_id:
        a = a[a.rule_id == rule_id]
    return set(a.receivable_id)


# --------------------------------------------------------------------------
# exclude_if
# --------------------------------------------------------------------------

DPD_TAPE = [("A1", "O1", 100, 0), ("A2", "O2", 200, 95), ("A3", "O3", 300, 30)]


@pytest.mark.parametrize(
    "op,value,expected",
    [
        (">", 90, {"A2"}),
        (">=", 30, {"A2", "A3"}),
        ("<", 30, {"A1"}),
        ("<=", 30, {"A1", "A3"}),
        ("==", 30, {"A3"}),
        ("!=", 30, {"A1", "A2"}),
        ("in", [0, 95], {"A1", "A2"}),
        ("not_in", [0], {"A2", "A3"}),
    ],
)
def test_exclude_if_ops(as_of, op, value, expected):
    res = compute(tiny_tape(DPD_TAPE), rs(rule(id="x", type="exclude_if", field="days_past_due", op=op, value=value), AR_100), as_of)
    assert excluded_ids(res) == expected
    bal = {"A1": 100, "A2": 200, "A3": 300}
    assert res.certificate.total_ineligible == D(sum(bal[i] for i in expected))
    assert res.certificate.eligible_pool == D(600) - res.certificate.total_ineligible


def test_exclude_if_bool_and_country(as_of):
    tape = tiny_tape(
        [
            ("A1", "O1", 100, 0, "US", True, False),
            ("A2", "O2", 200, 0, "ca", False, False),  # lower-case country is normalised
            ("A3", "O3", 300, 0, "MX", False, True),
            ("A4", "O4", 400, 0, "US", False, False),
        ]
    )
    rules = rs(
        rule(id="aff", type="exclude_if", field="is_affiliate", op="==", value=True),
        rule(id="gov", type="exclude_if", field="is_government", op="==", value=True),
        rule(id="cty", type="exclude_if", field="obligor_country", op="not_in", value=["US", "CA"]),
        AR_100,
    )
    res = compute(tape, rules, as_of)
    assert excluded_ids(res, "aff") == {"A1"}
    assert excluded_ids(res, "gov") == {"A3"}
    assert excluded_ids(res, "cty") == set()  # A3 (MX) already excluded by 'gov'
    assert res.certificate.eligible_pool == D(600)


def test_exclude_if_on_balance(as_of):
    res = compute(tiny_tape(DPD_TAPE), rs(rule(id="max", type="exclude_if", field="balance", op=">", value=250), AR_100), as_of)
    assert excluded_ids(res) == {"A3"}


# --------------------------------------------------------------------------
# cross_age
# --------------------------------------------------------------------------

XAGE_TAPE = [("X1", "X", 100, 100), ("X2", "X", 300, 0), ("Y1", "Y", 500, 0)]


def test_cross_age_excludes_entire_obligor(as_of):
    rules = rs(rule(id="xa", type="cross_age", dpd_gt=90, threshold_pct="0.20"), AR_100)
    res = compute(tiny_tape(XAGE_TAPE), rules, as_of)
    assert excluded_ids(res, "xa") == {"X1", "X2"}  # current X2 goes too
    assert res.certificate.total_ineligible == D(400)
    assert "25.00% of balance > 90 DPD" in res.audit.reason.iloc[0]


def test_cross_age_threshold_is_strict(as_of):
    rules = rs(rule(id="xa", type="cross_age", dpd_gt=90, threshold_pct="0.25"), AR_100)
    res = compute(tiny_tape(XAGE_TAPE), rules, as_of)  # exactly 25% -> not cross-aged
    assert res.certificate.total_ineligible == D(0)


def test_cross_age_after_exclude_if_counts_only_remaining(as_of):
    rules = rs(
        rule(id="dpd", type="exclude_if", field="days_past_due", op=">", value=90),
        rule(id="xa", type="cross_age", dpd_gt=90, threshold_pct="0.20"),
        AR_100,
    )
    res = compute(tiny_tape(XAGE_TAPE), rules, as_of)
    items = {li.rule_id: li.amount for li in res.certificate.ineligibles}
    assert items == {"dpd": D(100), "xa": D(300)}
    assert res.certificate.total_ineligible == D(400)


# --------------------------------------------------------------------------
# concentration_cap
# --------------------------------------------------------------------------


def test_concentration_partial_exclusion(as_of):
    tape = tiny_tape([("A1", "A", 400, 0), ("A2", "A", 200, 0), ("B1", "B", 200, 0), ("C1", "C", 200, 0)])
    rules = rs(rule(id="cap", type="concentration_cap", max_pct="0.40"), AR_100)
    c = compute(tape, rules, as_of).certificate
    assert c.eligible_pool == D(1000)
    assert c.total_concentration_excess == D(200)  # A: 600 - 0.4 * 1000
    assert c.net_eligible_pool == D(800)  # A is capped, not removed
    assert c.total_ineligible == D(0)


def test_concentration_by_country(as_of):
    tape = tiny_tape([("A1", "A", 700, 0, "US"), ("B1", "B", 300, 0, "CA")])
    rules = rs(rule(id="cap", type="concentration_cap", group_by="obligor_country", max_pct="0.50"), AR_100)
    res = compute(tape, rules, as_of)
    assert res.certificate.total_concentration_excess == D(200)
    assert res.audit.group.tolist() == ["obligor_country=US"]


def test_cross_age_then_concentration_interaction(as_of):
    """Cross-aging runs first; concentration is measured on the smaller eligible
    pool, so removing obligor A pushes obligor B over its cap."""
    tape = tiny_tape(
        [
            ("A1", "A", 300, 0),
            ("A2", "A", 200, 120),  # A is 40% aged -> cross-aged out entirely
            ("B1", "B", 300, 0),
            ("C1", "C", 100, 0),
            ("D1", "D", 100, 0),
        ]
    )
    cap = rule(id="cap", type="concentration_cap", max_pct="0.40")
    xa = rule(id="xa", type="cross_age", dpd_gt=90, threshold_pct="0.30")

    with_xa = compute(tape, rs(xa, cap, AR_100), as_of).certificate
    assert with_xa.total_ineligible == D(500)
    assert with_xa.eligible_pool == D(500)
    assert with_xa.total_concentration_excess == D(100)  # B: 300 - 0.4 * 500
    assert with_xa.borrowing_base == D(400)

    without = compute(tape, rs(cap, AR_100), as_of).certificate
    assert without.eligible_pool == D(1000)
    assert without.total_concentration_excess == D(100)  # A: 500 - 400; B is under cap
    conc_rows = compute(tape, rs(xa, cap, AR_100), as_of).audit.query("rule_id == 'cap'")
    assert conc_rows.group.tolist() == ["obligor_id=B"]


# --------------------------------------------------------------------------
# Double exclusion
# --------------------------------------------------------------------------


def test_double_exclusion_counted_once(as_of):
    tape = tiny_tape([("A1", "O1", 100, 120, "US", True), ("A2", "O2", 900, 0)])
    rules = rs(
        rule(id="aff", type="exclude_if", field="is_affiliate", op="==", value=True),
        rule(id="dpd", type="exclude_if", field="days_past_due", op=">", value=90),
        AR_100,
    )
    res = compute(tape, rules, as_of)
    c = res.certificate
    assert {li.rule_id: li.amount for li in c.ineligibles} == {"aff": D(100), "dpd": D(0)}
    assert c.total_ineligible == D(100)
    assert c.eligible_pool == D(900)

    a1 = res.audit[res.audit.receivable_id == "A1"]
    assert a1.rule_id.tolist() == ["aff", "dpd"]  # both reasons listed
    assert a1.is_primary.tolist() == [True, False]
    assert a1.amount_excluded.tolist() == [D(100), D(0)]
    assert "already excluded" in a1.reason.iloc[1]


def test_audit_reconciles_to_certificate(as_of):
    tape = tiny_tape([("A1", "A", 600, 0), ("A2", "A", 50, 120, "US", True), ("B1", "B", 350, 0, "DE")])
    rules = rs(
        rule(id="aff", type="exclude_if", field="is_affiliate", op="==", value=True),
        rule(id="dpd", type="exclude_if", field="days_past_due", op=">", value=90),
        rule(id="cty", type="exclude_if", field="obligor_country", op="!=", value="US"),
        rule(id="cap", type="concentration_cap", max_pct="0.5"),
        AR_100,
    )
    res = compute(tape, rules, as_of)
    a, c = res.audit, res.certificate
    row_level = a[a.rule_type.isin(["exclude_if", "cross_age"])]
    assert sum(row_level.amount_excluded, D(0)) == c.total_ineligible
    assert sum(a[a.rule_type == "concentration_cap"].amount_excluded, D(0)) == c.total_concentration_excess
    assert c.gross_pool - c.total_ineligible - c.total_concentration_excess == c.net_eligible_pool


# --------------------------------------------------------------------------
# Advance rate, reserves, facility limit, availability
# --------------------------------------------------------------------------

FLAT = [("A1", "A", 500, 0), ("B1", "B", 500, 0)]


def test_advance_rate_and_reserves(as_of):
    rules = rs(
        rule(id="ar", type="advance_rate", value="0.80"),
        rule(id="r_fixed", type="reserve", amount="50"),
        rule(id="r_pct", type="reserve", pct="0.05"),
    )
    c = compute(tiny_tape(FLAT), rules, as_of).certificate
    assert c.advanced_amount == D(800)
    assert [li.amount for li in c.reserves] == [D(50), D(50)]
    assert c.borrowing_base == D(700)


def test_borrowing_base_floored_at_zero(as_of):
    rules = rs(rule(id="ar", type="advance_rate", value="0.80"), rule(id="r", type="reserve", amount="5000"))
    assert compute(tiny_tape(FLAT), rules, as_of).certificate.borrowing_base == D(0)


@pytest.mark.parametrize(
    "outstanding,available,availability,deficiency",
    [(500, 600, 100, False), (600, 600, 0, False), (650, 600, -50, True)],
)
def test_facility_limit_and_deficiency(as_of, outstanding, available, availability, deficiency):
    rules = rs(rule(id="ar", type="advance_rate", value="0.70"), rule(id="fl", type="facility_limit", amount="600"))
    c = compute(tiny_tape(FLAT), rules, as_of, outstanding_loans=outstanding).certificate
    assert c.borrowing_base == D(700)
    assert c.available_borrowing_base == D(available)  # min(BB, limit)
    assert c.availability == D(availability)
    assert c.deficiency is deficiency
    assert c.deficiency_amount == D(max(outstanding - available, 0))


def test_missing_advance_rate_is_an_error(as_of):
    with pytest.raises(EngineError, match="advance_rate"):
        compute(tiny_tape(FLAT), rs(rule(id="cap", type="concentration_cap", max_pct="0.5")), as_of)


def test_rounding_half_up_to_cents():
    assert cents(100.005) == D("100.01")
    assert cents(D("0.125")) == D("0.13")
    assert cents(0.1 + 0.2) == D("0.30")


# --------------------------------------------------------------------------
# Tape preparation
# --------------------------------------------------------------------------


def test_dpd_derived_from_due_date(as_of):
    tape = tiny_tape([("A1", "A", 100, 0), ("B1", "B", 100, 0)]).drop(columns="days_past_due")
    tape["due_date"] = ["2026-08-01", "2026-12-15"]  # 121 days late / not yet due
    rules = rs(rule(id="dpd", type="exclude_if", field="days_past_due", op=">", value=90), AR_100)
    res = compute(tape, rules, as_of)
    assert excluded_ids(res) == {"A1"}


def test_bad_tapes_rejected(as_of):
    rules = rs(AR_100)
    with pytest.raises(EngineError, match="duplicate"):
        compute(tiny_tape([("A1", "A", 1, 0), ("A1", "B", 2, 0)]), rules, as_of)
    with pytest.raises(EngineError, match="missing required"):
        compute(tiny_tape(FLAT).drop(columns="balance"), rules, as_of)
    with pytest.raises(EngineError, match="no field"):
        compute(
            tiny_tape(FLAT).drop(columns="is_affiliate"),
            rs(rule(id="a", type="exclude_if", field="is_affiliate", op="==", value=True), AR_100),
            as_of,
        )


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------


def test_determinism_byte_identical(as_of):
    from conftest import DEALS_DIR

    tape = pd.read_csv(DEALS_DIR / "deal_a" / "tape_canonical.csv")
    rules = RuleSet.model_validate_json((DEALS_DIR / "deal_a" / "rules.json").read_text(encoding="utf-8"))
    first = compute(tape, rules, as_of, 15_000_000).to_bytes()
    second = compute(tape.copy(), rules, as_of, 15_000_000).to_bytes()
    assert first == second
    shuffled = tape.sample(frac=1, random_state=7).reset_index(drop=True)
    assert compute(shuffled, rules, as_of, 15_000_000).to_bytes() == first  # row order is irrelevant


# --------------------------------------------------------------------------
# DSL validation
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        [rule(id="c", type="concentration_cap", max_pct="10")],  # 10 instead of 0.10
        [rule(id="x", type="exclude_if", field="days_past_due", op="in", value=90)],
        [rule(id="x", type="exclude_if", field="days_past_due", op=">", value=[90])],
        [rule(id="x", type="exclude_if", field="not_a_field", op=">", value=90)],
        [rule(id="r", type="reserve", amount="1", pct="0.1")],
        [rule(id="r", type="reserve")],
        [AR_100, rule(id="ar2", type="advance_rate", value="0.5")],
        [AR_100, AR_100],
        [rule(id="z", type="haircut", value="0.1")],
        [{"id": "ar", "type": "advance_rate", "value": "0.8"}],  # no citation
    ],
)
def test_dsl_rejects_invalid_rules(bad):
    with pytest.raises(ValidationError):
        RuleSet.model_validate({"rules": bad})
