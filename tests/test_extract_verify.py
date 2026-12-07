from __future__ import annotations

import json

import pytest

from basecheck.extract import extract_rules, load_rules, rule_to_wire, wire_schema
from basecheck.llm import LLMError, ScriptedLLM
from basecheck.pdftext import page_texts
from basecheck.schema import RuleSet
from basecheck.verify import UNVERIFIED, VERIFIED, highlight, match_quote, verified_only, verify_rules
from conftest import DEALS_DIR

DEALS = ["deal_a", "deal_b", "deal_c"]
def gt_rules(deal) -> RuleSet:
    return load_rules(DEALS_DIR / deal / "rules.json")


def wire_answer(deal) -> dict:
    return {"rules": [rule_to_wire(r) for r in gt_rules(deal).rules]}


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------


@pytest.mark.parametrize("deal", DEALS)
def test_extraction_round_trips_to_ground_truth(deal):
    llm = ScriptedLLM([wire_answer(deal)])
    res = extract_rules(DEALS_DIR / deal / "agreement.pdf", llm, deal_name=gt_rules(deal).deal_name)
    assert res.ruleset == gt_rules(deal)
    assert res.dropped == [] and res.attempts == 1
    # The model saw every page with explicit page markers.
    user = llm.calls[0]["user"]
    n = len(page_texts(DEALS_DIR / deal / "agreement.pdf"))
    assert all(f"=== PAGE {i} ===" in user for i in range(1, n + 1))


def test_wire_schema_is_strict():
    s = wire_schema()
    item = s["properties"]["rules"]["items"]
    assert item["additionalProperties"] is False
    assert set(item["required"]) == set(item["properties"])


def test_percent_written_as_whole_number_is_retried():
    good = wire_answer("deal_a")
    bad = json.loads(json.dumps(good))
    conc = next(r for r in bad["rules"] if r["type"] == "concentration_cap")
    conc["max_pct"] = 10  # "10%" transcribed as 10 instead of 0.10
    llm = ScriptedLLM([bad, good])
    res = extract_rules(DEALS_DIR / "deal_a" / "agreement.pdf", llm)
    assert res.attempts == 2
    assert "conc_obligor" in llm.calls[1]["user"] and "less than or equal to 1" in llm.calls[1]["user"]
    assert next(r for r in res.ruleset.rules if r.type == "concentration_cap").max_pct == gt_rules("deal_a").of_type(
        "concentration_cap"
    )[0].max_pct


def test_still_invalid_rules_are_dropped_not_repaired():
    bad = wire_answer("deal_a")
    conc = next(r for r in bad["rules"] if r["type"] == "concentration_cap")
    conc["max_pct"] = 10
    res = extract_rules(DEALS_DIR / "deal_a" / "agreement.pdf", ScriptedLLM([bad, bad]))
    assert [d["rule"]["id"] for d in res.dropped] == ["conc_obligor"]
    assert not res.ruleset.of_type("concentration_cap")
    assert len(res.ruleset.rules) == len(gt_rules("deal_a").rules) - 1


def test_duplicate_advance_rates_trigger_retry_then_first_kept():
    ans = wire_answer("deal_c")
    ar = next(r for r in ans["rules"] if r["type"] == "advance_rate")
    ans["rules"].append({**ar, "id": "advance_rate_2", "value_json": "0.5"})
    res = extract_rules(DEALS_DIR / "deal_c" / "agreement.pdf", ScriptedLLM([ans, ans]))
    assert res.attempts == 2
    assert [r.id for r in res.ruleset.of_type("advance_rate")] == ["advance_rate"]
    assert any("singleton" in d["error"] for d in res.dropped)


def test_llm_failure_on_both_attempts_raises():
    llm = ScriptedLLM([])
    with pytest.raises(LLMError):
        extract_rules(DEALS_DIR / "deal_a" / "agreement.pdf", llm)


# --------------------------------------------------------------------------
# Citation verification
# --------------------------------------------------------------------------


@pytest.mark.parametrize("deal", DEALS)
def test_ground_truth_citations_verify(deal):
    res = verify_rules(gt_rules(deal), DEALS_DIR / deal / "agreement.pdf")
    assert all(v.status == VERIFIED and v.matched_page == v.cited_page for v in res.values())


@pytest.fixture(scope="module")
def pages_a():
    return page_texts(DEALS_DIR / "deal_a" / "agreement.pdf")


def test_fabricated_quote_rejected(pages_a):
    v = match_quote("The Borrower may draw up to one hundred million Dollars ($100,000,000) at any time.", pages_a, 2)
    assert v.status == UNVERIFIED
    assert v.score < 90


def test_tampered_number_rejected_even_with_high_fuzzy_score(pages_a):
    real = match_quote('The "Advance Rate" shall be eighty-five percent (85%)', pages_a, 2)
    fake = match_quote('The "Advance Rate" shall be ninety-five percent (95%)', pages_a, 2)
    assert real.status == VERIFIED
    assert fake.status == UNVERIFIED
    assert fake.score >= 90  # fuzzy alone would have accepted it...
    assert "95" in fake.reason  # ...the number check catches it


def test_adjacent_page_accepted_far_page_rejected(pages_a):
    quote = "the Obligor thereof is not an Affiliate of the Borrower or the Originator"  # on page 4
    near = match_quote(quote, pages_a, 3)
    assert near.status == VERIFIED and near.matched_page == 4 and "cited page 3" in near.reason
    assert match_quote(quote, pages_a, 1).status == UNVERIFIED


def test_whitespace_and_case_insensitive(pages_a):
    v = match_quote('the  "ADVANCE RATE" shall be\neighty-five percent (85%)', pages_a, 2)
    assert v.status == VERIFIED


def test_unverified_rules_excluded_from_computation(pages_a):
    rules = gt_rules("deal_a")
    data = json.loads(rules.model_dump_json())
    data["rules"][0]["source"]["quote"] = "Receivables more than thirty (30) days past due are ineligible"
    tampered = RuleSet.model_validate(data)
    res = verify_rules(tampered, pages_a)
    assert not res["elig_defaulted"].ok
    kept = verified_only(tampered, res)
    assert "elig_defaulted" not in [r.id for r in kept.rules]
    assert len(kept.rules) == len(rules.rules) - 1


def test_highlight_wraps_match_and_escapes_html(pages_a):
    v = match_quote('The "Advance Rate" shall be eighty-five percent (85%)', pages_a, 2)
    html = highlight(pages_a[1], v)
    assert "<mark>The &quot;Advance Rate&quot; shall be eighty-five percent (85%)</mark>" in html


# --------------------------------------------------------------------------
# Elided quotes ("a ... b"), as seen from gpt-oss in the live eval
# --------------------------------------------------------------------------

ELIDED_REAL = 'aggregate principal amount ... not to exceed thirty million Dollars ($30,000,000) (the "Facility Limit").'


@pytest.fixture(scope="module")
def pages_c():
    return page_texts(DEALS_DIR / "deal_c" / "agreement.pdf")


@pytest.mark.parametrize("ellipsis", ["...", "…", ". . ."])
def test_elided_real_quote_verifies(pages_c, ellipsis):
    v = match_quote(ELIDED_REAL.replace("...", ellipsis), pages_c, 2)
    assert v.status == VERIFIED and "elided" in v.reason


@pytest.mark.parametrize(
    "quote,why",
    [
        ('aggregate principal amount ... not to exceed forty million Dollars ($40,000,000)', "fabricated piece"),
        ('not to exceed thirty million Dollars ($30,000,000) ... aggregate principal amount at any time', "out of order"),
        ('the Lenders ... ($30,000,000)', "pieces too short"),
        ('aggregate principal amount ... The "Advance Rate" shall be ninety percent (90%)', "pieces from far apart are fine only if verbatim"),
    ],
)
def test_elided_quote_rejections(pages_c, quote, why):
    v = match_quote(quote, pages_c, 2)
    if why.startswith("pieces from far apart"):
        assert v.status == VERIFIED  # both pieces really are on page 2, in order
    else:
        assert v.status == UNVERIFIED, why


def test_groq_waits_out_token_rate_limit(monkeypatch):
    from basecheck.llm import GroqLLM

    monkeypatch.setattr("basecheck.llm.time.sleep", lambda s: None)
    ok = (200, {}, {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}], "usage": {}})
    replies = [(429, {"retry-after": "30"}, {"error": {"message": "TPM"}})] * 8 + [ok]
    assert GroqLLM(api_key="k", post=lambda b: replies.pop(0)).complete_json("s", "u", {}).data == {}
