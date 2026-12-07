"""Credit agreement PDF -> typed rules (rules.json) via the LLM.

The model reads the agreement's text page by page and returns rules in a flat
"wire" format (one object shape for every rule type, irrelevant fields null).
That shape is easy to constrain with a JSON schema; we then convert it to the
typed DSL and validate it with pydantic. Invalid output is sent back to the
model with the validation errors once; rules that are still invalid are
dropped and reported, never repaired by guesswork.

The model never computes anything: it transcribes terms ("ten percent (10%)"
-> 0.10) and cites where it found them. ``verify.py`` then checks every
citation against the PDF.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from .llm import LLM, LLMError, Usage
from .pdftext import page_texts
from .schema import CANONICAL_FIELDS, RULE_TYPES, Rule, RuleSet

_RULE_ADAPTER = TypeAdapter(Rule)

SYSTEM = """You are a structured-credit analyst. You read a credit agreement and transcribe \
its borrowing-base terms into a small typed rule language. A deterministic engine (not you) \
will compute the borrowing base from your rules, so transcribe terms exactly; never compute.

RULE TYPES (field "type"):
- exclude_if: a receivable is INELIGIBLE when `field op value` is true.
    Write the condition that EXCLUDES, e.g. criterion "is not a Defaulted Receivable (more than
    ninety (90) days past due)" -> field=days_past_due, op=">", value=90.
    "Obligor is not an Affiliate" -> field=is_affiliate, op="==", value=true.
    "Obligor located in the United States or Canada" -> field=obligor_country, op="not_in", value=["US","CA"].
    "Outstanding Balance does not exceed $250,000" -> field=balance, op=">", value=250000.
- cross_age: if MORE than threshold_pct of an obligor's total balance is more than dpd_gt days past due,
    ALL of that obligor's receivables are ineligible. Set group_by="obligor_id".
- concentration_cap: each obligor's eligible balance above max_pct x total eligible balance is excess.
    Set group_by="obligor_id" (or "obligor_country" for a per-country limit), basis="eligible_balance".
- advance_rate: value = the advance rate.
- reserve: a fixed dollar `amount`, OR a `pct` of eligible balance net of concentration excess (exactly one).
- facility_limit: amount = maximum facility size / commitment in USD.

CONVENTIONS:
- Percentages are decimal fractions: ten percent (10%) -> 0.10; twelve and one-half percent -> 0.125.
- Money is a plain number in USD: twenty-five million Dollars ($25,000,000) -> 25000000.
- Days are integers. Countries are ISO 3166 alpha-2 codes.
- tape fields: receivable_id, obligor_id, obligor_name, balance, invoice_date, due_date,
  days_past_due, obligor_country, is_affiliate, is_government.
- Resolve defined terms: if an eligibility criterion uses a defined term ("Defaulted Receivable",
  "Approved Country"), take the number/list from the term's definition.
- Amendments override the original text. If an amendment changes a term, output ONLY the amended
  value, and cite the amendment.
- SKIP criteria that cannot be expressed with the tape fields above (true sale, valid invoice,
  currency, title/liens, etc.). Do not invent rules; output only what the agreement states.
- One advance_rate and at most one facility_limit.

CITATIONS (source): page = the page number shown in the "=== PAGE n ===" marker where the quote
appears; section = clause reference (e.g. "Section 5.01(d)"); quote = text copied VERBATIM, character
for character, from that page: one contiguous span of 10-300 characters that contains the term
(including the number words/figures). Prefer the span stating the number. Do not paraphrase,
do not join text from different places, do not fix typos.

ids: short snake_case, unique (e.g. elig_dpd, elig_affiliate, cross_age, conc_obligor, advance_rate)."""


def wire_schema() -> dict:
    """JSON schema of the flat wire format handed to the model."""
    nullable = lambda t: {"type": [t, "null"]}  # noqa: E731
    rule = {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "type": {"type": "string", "enum": list(RULE_TYPES)},
            "description": {"type": "string"},
            "field": {"type": ["string", "null"], "enum": [*CANONICAL_FIELDS, None]},
            "op": {"type": ["string", "null"], "enum": [">", ">=", "<", "<=", "==", "!=", "in", "not_in", None]},
            "value_json": {
                **nullable("string"),
                "description": "exclude_if value as JSON (e.g. 90, true, \"US\", [\"US\",\"CA\"]); advance_rate value as a decimal (e.g. 0.85)",
            },
            "group_by": {"type": ["string", "null"], "enum": ["obligor_id", "obligor_country", None]},
            "dpd_gt": nullable("integer"),
            "threshold_pct": nullable("number"),
            "max_pct": nullable("number"),
            "amount": nullable("number"),
            "pct": nullable("number"),
            "source": {
                "type": "object",
                "properties": {
                    "page": {"type": "integer"},
                    "section": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["page", "section", "quote"],
                "additionalProperties": False,
            },
        },
        "required": [
            "id", "type", "description", "field", "op", "value_json", "group_by",
            "dpd_gt", "threshold_pct", "max_pct", "amount", "pct", "source",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"rules": {"type": "array", "items": rule}},
        "required": ["rules"],
        "additionalProperties": False,
    }


_TYPE_FIELDS = {
    "exclude_if": ("field", "op", "value"),
    "cross_age": ("group_by", "dpd_gt", "threshold_pct"),
    "concentration_cap": ("group_by", "max_pct"),
    "advance_rate": ("value",),
    "reserve": ("amount", "pct"),
    "facility_limit": ("amount",),
}


def _num(v):
    """Numbers become strings so pydantic parses them as exact Decimals."""
    return repr(v) if isinstance(v, float) else v


def wire_to_rule(w: dict) -> dict:
    """Convert one flat wire rule into a DSL rule dict (not yet validated)."""
    t = w.get("type")
    out: dict = {"id": w.get("id"), "type": t, "description": w.get("description") or "", "source": w.get("source")}
    value = None
    if w.get("value_json") is not None:
        try:
            value = json.loads(w["value_json"])
        except (json.JSONDecodeError, TypeError):
            value = w["value_json"]  # a bare string such as US
    for k in _TYPE_FIELDS.get(t, ()):
        v = value if k == "value" else w.get(k)
        if v is None:
            continue
        if t != "exclude_if" or k != "value":
            v = _num(v)
        out[k] = v
    if t == "concentration_cap":
        out["basis"] = "eligible_balance"
    return out


def rule_to_wire(rule) -> dict:
    """Typed rule -> flat wire dict (inverse of :func:`wire_to_rule`; used by replay/tests)."""
    d = json.loads(rule.model_dump_json())
    w = {k: None for k in ("field", "op", "value_json", "group_by", "dpd_gt", "threshold_pct", "max_pct", "amount", "pct")}
    w.update(id=d["id"], type=d["type"], description=d.get("description", ""), source=d["source"])
    for k in ("field", "op", "group_by", "dpd_gt"):
        if d.get(k) is not None:
            w[k] = d[k]
    for k in ("threshold_pct", "max_pct", "amount", "pct"):
        if d.get(k) is not None:
            w[k] = float(d[k])
    if d["type"] == "exclude_if":
        w["value_json"] = json.dumps(d["value"])
    elif d["type"] == "advance_rate":
        w["value_json"] = str(d["value"])
    return w


@dataclass
class ExtractionResult:
    ruleset: RuleSet
    dropped: list[dict] = field(default_factory=list)  # {"rule": ..., "error": ...}
    raw: list[dict] = field(default_factory=list)  # last raw wire output
    usage: Usage = field(default_factory=Usage)
    attempts: int = 0


def _validate(wire_rules: list[dict]) -> tuple[list, list[dict]]:
    good, bad = [], []
    for w in wire_rules:
        d = wire_to_rule(w)
        try:
            good.append(_RULE_ADAPTER.validate_python(d))
        except ValidationError as e:
            msgs = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
            bad.append({"rule": w, "error": msgs})
    return good, bad


def _set_errors(rules: list) -> list[str]:
    errs = []
    ids = [r.id for r in rules]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        errs.append(f"duplicate rule ids {dup}")
    for single in ("advance_rate", "facility_limit"):
        n = sum(r.type == single for r in rules)
        if n > 1:
            errs.append(f"{n} '{single}' rules; output exactly one (the one in effect after amendments)")
    if not any(r.type == "advance_rate" for r in rules):
        errs.append("no advance_rate rule")
    return errs


def format_pages(pages: list[str]) -> str:
    return "\n\n".join(f"=== PAGE {i} ===\n{t}" for i, t in enumerate(pages, 1))


def extract_rules(pdf: str | Path | bytes, llm: LLM, deal_name: str = "") -> ExtractionResult:
    pages = page_texts(pdf)
    doc = format_pages(pages)
    base = f"Credit agreement ({len(pages)} pages):\n\n{doc}\n\nExtract the borrowing-base rules."
    usage = Usage()
    feedback = ""
    good: list = []
    bad: list[dict] = []
    raw: list[dict] = []
    last_error = "model returned no rules"
    for attempt in range(1, 3):
        user = base + feedback
        try:
            resp = llm.complete_json(SYSTEM, user, wire_schema(), max_tokens=16000)
        except LLMError as e:
            last_error = str(e)
            feedback = f"\n\nYour previous answer failed: {e}. Return valid JSON matching the schema."
            continue
        usage.add(resp)
        raw = list(resp.data.get("rules", [])) if isinstance(resp.data, dict) else []
        good, bad = _validate(raw)
        set_errs = _set_errors(good)
        if not bad and not set_errs:
            break
        if attempt == 1:
            problems = [f"rule {b['rule'].get('id')!r}: {b['error']}" for b in bad] + set_errs
            feedback = (
                "\n\nYour previous answer had these problems:\n- " + "\n- ".join(problems)
                + "\nReturn the complete corrected rule list."
            )
    if not raw and not good:
        raise LLMError(f"extraction failed: no usable model output (last error: {last_error})")

    # Last resort after the retry: keep the first of any duplicated singleton/id.
    kept, seen_ids, seen_single = [], set(), set()
    for r in good:
        if r.id in seen_ids or (r.type in ("advance_rate", "facility_limit") and r.type in seen_single):
            bad.append({"rule": r.model_dump(mode="json"), "error": "duplicate id / singleton rule dropped"})
            continue
        seen_ids.add(r.id)
        if r.type in ("advance_rate", "facility_limit"):
            seen_single.add(r.type)
        kept.append(r)
    return ExtractionResult(
        ruleset=RuleSet(deal_name=deal_name, rules=kept), dropped=bad, raw=raw, usage=usage, attempts=attempt
    )


def load_rules(path: str | Path) -> RuleSet:
    return RuleSet.model_validate_json(Path(path).read_text(encoding="utf-8"))


def dump_rules(rules: RuleSet) -> str:
    return rules.model_dump_json(indent=2) + "\n"


def main() -> None:
    """python -m basecheck.extract agreement.pdf [-o rules.json]"""
    import argparse
    import sys

    from .llm import get_llm
    from .verify import verify_rules

    ap = argparse.ArgumentParser(description="Extract borrowing-base rules from a credit agreement PDF.")
    ap.add_argument("pdf")
    ap.add_argument("-o", "--out", help="write rules.json here")
    ap.add_argument("--deal-name", default="")
    args = ap.parse_args()
    llm = get_llm()
    if llm is None:
        sys.exit("No LLM configured: set ANTHROPIC_API_KEY or GROQ_API_KEY")
    res = extract_rules(args.pdf, llm, args.deal_name)
    checks = verify_rules(res.ruleset, args.pdf)
    for r in res.ruleset.rules:
        v = checks[r.id]
        print(f"{v.status:<10} {v.score:>5.1f}  p{r.source.page:<2} {r.id:<22} {r.type}")
    for d in res.dropped:
        print(f"DROPPED    {d['rule'].get('id')}: {d['error']}")
    u = res.usage
    print(f"{u.calls} call(s), {u.input_tokens} in / {u.output_tokens} out tokens, {u.latency_s:.1f}s, ${u.cost_usd:.4f}")
    if args.out:
        Path(args.out).write_text(dump_rules(res.ruleset), encoding="utf-8")


if __name__ == "__main__":
    main()
