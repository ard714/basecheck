"""Pure data helpers behind the UI (no Streamlit imports, unit-testable)."""
from __future__ import annotations

import json
from decimal import Decimal

import pandas as pd

from .engine import Certificate
from .schema import RuleSet
from .verify import Verification

ZERO = Decimal("0")


def fmt_money(x) -> str:
    x = Decimal(x)
    return f"-${abs(x):,.2f}" if x < 0 else f"${x:,.2f}"


def fmt_pct(x) -> str:
    return f"{Decimal(x) * 100:.2f}".rstrip("0").rstrip(".") + "%"


def rule_params(r) -> str:
    """One-line human description of a rule's parameters."""
    t = r.type
    if t == "exclude_if":
        v = r.value
        v = fmt_money(v) if r.field == "balance" and not isinstance(v, list) else json.dumps(v, default=str)
        return f"exclude if {r.field} {r.op} {v}"
    if t == "cross_age":
        return f"> {fmt_pct(r.threshold_pct)} of {r.group_by} balance over {r.dpd_gt} DPD -> whole {r.group_by} ineligible"
    if t == "concentration_cap":
        return f"{r.group_by} capped at {fmt_pct(r.max_pct)} of eligible pool"
    if t == "advance_rate":
        return fmt_pct(r.value)
    if t == "reserve":
        return fmt_money(r.amount) if r.amount is not None else f"{fmt_pct(r.pct)} of net eligible"
    if t == "facility_limit":
        return fmt_money(r.amount)
    return ""


def rules_table(rules: RuleSet, checks: dict[str, Verification], included: dict[str, bool], edited: set[str]) -> pd.DataFrame:
    rows = []
    for r in rules.rules:
        v = checks.get(r.id)
        status = v.status if v else "UNVERIFIED"
        if r.id in edited:
            status += " · EDITED"
        rows.append(
            {
                "use": included.get(r.id, bool(v and v.ok)),
                "status": status,
                "id": r.id,
                "type": r.type,
                "parameters": rule_params(r),
                "page": r.source.page,
                "section": r.source.section,
                "match": v.score if v else 0.0,
                "quote": r.source.quote,
            }
        )
    return pd.DataFrame(rows)


def waterfall_steps(c: Certificate) -> pd.DataFrame:
    """Steps from gross pool to availability.

    kind: total (absolute bar from 0) | delta (floating bar, negative = deduction).
    Every delta step's ``start``/``end`` chain from the previous running total, so
    the chart reconciles exactly to the certificate.
    """
    steps: list[tuple[str, str, Decimal]] = [("Gross pool", "total", c.gross_pool)]
    for li in c.ineligibles:
        if li.amount:
            steps.append((li.rule_id, "delta", -li.amount))
    steps.append(("Eligible pool", "total", c.eligible_pool))
    for li in c.concentration_excess:
        if li.amount:
            steps.append((li.rule_id, "delta", -li.amount))
    steps.append(("Net eligible", "total", c.net_eligible_pool))
    steps.append((f"Advance rate {fmt_pct(c.advance_rate)}", "delta", c.advanced_amount - c.net_eligible_pool))
    # Reserves, capped so the chart honours the zero floor on the borrowing base.
    room = c.advanced_amount
    for li in c.reserves:
        amt = min(li.amount, max(room, ZERO))
        room -= amt
        steps.append((li.rule_id, "delta", -amt))
    steps.append(("Borrowing base", "total", c.borrowing_base))
    if c.available_borrowing_base < c.borrowing_base:
        steps.append(("Facility limit cap", "delta", c.available_borrowing_base - c.borrowing_base))
        steps.append(("Available BB", "total", c.available_borrowing_base))
    steps.append(("Outstanding loans", "delta", -c.outstanding_loans))
    steps.append(("Availability", "total", c.availability))

    rows, running = [], ZERO
    for i, (label, kind, amt) in enumerate(steps):
        if kind == "total":
            start, end = ZERO, amt
            running = amt
        else:
            start, end = running, running + amt
            running = end
        rows.append(
            {
                "order": i,
                "step": label,
                "kind": "Deduction" if kind == "delta" else ("Shortfall" if amt < 0 else "Subtotal"),
                "amount": float(amt),
                "start": float(start),
                "end": float(end),
                "label": fmt_money(amt),
            }
        )
    return pd.DataFrame(rows)


def line_items(c: Certificate) -> pd.DataFrame:
    """Certificate as a flat table with a citation per line."""

    def cite(ci):
        return (ci.page, ci.section, ci.quote) if ci else (None, "", "")

    rows = [("Gross pool", None, c.gross_pool, None)]
    rows += [(f"Less: {li.description or li.rule_id}", li.rule_id, -li.amount, li.citation) for li in c.ineligibles]
    rows.append(("Eligible pool", None, c.eligible_pool, None))
    rows += [(f"Less: {li.description or li.rule_id}", li.rule_id, -li.amount, li.citation) for li in c.concentration_excess]
    rows.append(("Net eligible pool", None, c.net_eligible_pool, None))
    rows.append((f"x Advance rate ({fmt_pct(c.advance_rate)})", "advance_rate", c.advanced_amount, c.advance_rate_citation))
    rows += [(f"Less: {li.description or li.rule_id}", li.rule_id, -li.amount, li.citation) for li in c.reserves]
    rows.append(("Borrowing base", None, c.borrowing_base, None))
    if c.facility_limit is not None:
        rows.append(("Facility limit", "facility_limit", c.facility_limit, c.facility_limit_citation))
    rows.append(("Available borrowing base = min(BB, limit)", None, c.available_borrowing_base, None))
    rows.append(("Less: outstanding loans", None, -c.outstanding_loans, None))
    rows.append(("Availability", None, c.availability, None))
    out = []
    for label, rid, amt, ci in rows:
        page, section, quote = cite(ci)
        out.append({"line": label, "rule_id": rid or "", "amount": float(amt), "page": page, "section": section, "quote": quote})
    df = pd.DataFrame(out)
    df["page"] = df["page"].astype("Int64")
    return df
