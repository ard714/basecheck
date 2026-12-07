"""The eval harness scores mistakes as mistakes (not just the happy path)."""
from __future__ import annotations

import importlib.util
import json

import pytest

from basecheck.extract import rule_to_wire
from basecheck.llm import LLMResponse
from conftest import ROOT

spec = importlib.util.spec_from_file_location("run_eval", ROOT / "eval" / "run_eval.py")
run_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_eval)


class FixedLLM:
    model = "fixed"

    def __init__(self, gt, wire_rules):
        self.gt, self.wire = gt, wire_rules

    def complete_json(self, system, user, schema, max_tokens=16000):
        if "mappings" in schema["properties"]:
            data = {"mappings": [{"source": s, "target": t, "confidence": 1.0} for s, t in self.gt["header_mapping"].items()]}
        else:
            data = {"rules": self.wire}
        return LLMResponse(data=data, text=json.dumps(data), model=self.model)


@pytest.fixture(scope="module")
def ctx_c():
    return run_eval.load_deal("deal_c")


def wire(ctx):
    return [rule_to_wire(r) for r in ctx["expected"].rules]


def test_perfect_answer_scores_perfectly(ctx_c):
    r = run_eval.run_once(ctx_c, FixedLLM(ctx_c["gt"], wire(ctx_c)), 1)
    assert r["error"] is None and r["bb_match"]
    assert not r["fp"] and not r["fn"] and r["n_verified"] == r["n_rules"]


def test_amendment_trap_is_caught(ctx_c):
    """Using the pre-amendment 12.5% cap with a REAL quote: the citation verifies,
    but the rule is wrong and the borrowing base no longer matches."""
    w = wire(ctx_c)
    conc = next(x for x in w if x["type"] == "concentration_cap")
    conc["max_pct"] = 0.125
    conc["source"] = {
        "page": 5,
        "section": "Section 5.02",
        "quote": "owing by such Obligor exceeds twelve and one-half percent (12.5%) of the aggregate Outstanding Balance",
    }
    r = run_eval.run_once(ctx_c, FixedLLM(ctx_c["gt"], w), 1)
    assert r["n_verified"] == r["n_rules"]  # citation is genuine...
    assert [x["type"] for x in r["fp"]] == ["concentration_cap"]  # ...but the rule is wrong
    assert [x["type"] for x in r["fn"]] == ["concentration_cap"]
    assert r["bb_match"] is False


def test_equivalent_exclusion_counts_as_match(ctx_c):
    w = wire(ctx_c)
    dpd = next(x for x in w if x["id"] == "elig_defaulted")
    dpd["op"], dpd["value_json"] = ">=", "91"  # same rows as > 90
    r = run_eval.run_once(ctx_c, FixedLLM(ctx_c["gt"], w), 1)
    assert not r["fp"] and not r["fn"] and r["bb_match"]


def test_fabricated_citation_drops_rule_and_breaks_bb(ctx_c):
    w = wire(ctx_c)
    ar = next(x for x in w if x["type"] == "reserve")
    ar["source"]["quote"] = "a reserve of one million Dollars ($1,000,000) for servicing fees"
    r = run_eval.run_once(ctx_c, FixedLLM(ctx_c["gt"], w), 1)
    assert "reserve_dilution" in r["unverified"]
    assert r["bb_match"] is False  # the unverified reserve was excluded from the computation


def test_report_renders(ctx_c):
    r = run_eval.run_once(ctx_c, FixedLLM(ctx_c["gt"], wire(ctx_c)), 1)
    md = run_eval.report([r], "fixed", 1, replay=False)
    assert "| deal_c | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |" in md
    assert "| concentration_cap | 1 | 0 | 0 |" in md
