"""Deterministic borrowing-base engine.

No LLM is involved here. Given a canonical tape (DataFrame) and a list of typed
rules, it produces a :class:`Certificate` and a row-level audit table.

Order of operations (it matters):

1. **Gross pool** = sum(balance) over every row on the tape.
2. **Ineligibles.** Every ``exclude_if`` rule is evaluated (in rule order),
   then every ``cross_age`` rule. Cross-age shares are measured on the
   obligor's *gross* balance. A row hit by several rules is counted ONCE in
   the totals, attributed to the first rule that hit it; every hit is still
   listed in the audit trail (secondary hits carry ``amount_excluded = 0``).
3. **Eligible pool** = gross pool - ineligibles.
4. **Concentration excess.** For each ``concentration_cap`` rule, each
   group's eligible balance above ``max_pct x eligible pool`` is excess.
   Single pass: caps are measured against the eligible pool from step 3 and
   are not iterated to a fixed point. Excess from multiple cap rules is summed.
5. **Borrowing base** = advance_rate x (eligible - concentration excess)
   - reserves, floored at zero. Percentage reserves apply to the net eligible
   pool (eligible - concentration excess).
6. **Availability** = min(borrowing base, facility limit) - outstanding loans.
   A **BB deficiency** is flagged when outstanding > min(BB, facility limit).

Money is ``Decimal``; each computed line item is rounded to cents, half-up.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd
from pydantic import BaseModel

from .schema import (
    AdvanceRate,
    ConcentrationCap,
    CrossAge,
    ExcludeIf,
    FacilityLimit,
    Reserve,
    REQUIRED_FIELDS,
    RuleSet,
)

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

AUDIT_COLUMNS = [
    "receivable_id",
    "group",
    "rule_id",
    "rule_type",
    "amount_excluded",
    "is_primary",
    "reason",
    "page",
    "section",
    "quote",
]


class EngineError(ValueError):
    """Raised when the tape or rule set cannot be computed."""


def cents(x) -> Decimal:
    """Round to cents, half-up. Floats go through repr to avoid binary noise."""
    if isinstance(x, float):
        x = repr(x)
    return Decimal(x).quantize(CENT, rounding=ROUND_HALF_UP)


# --------------------------------------------------------------------------
# Output models
# --------------------------------------------------------------------------


class Citation(BaseModel):
    page: int
    section: str
    quote: str


class LineItem(BaseModel):
    rule_id: str
    rule_type: str
    description: str
    amount: Decimal
    row_count: int = 0
    citation: Citation | None = None


class Certificate(BaseModel):
    deal_name: str
    as_of_date: date
    tape_sha256: str
    rules_sha256: str
    receivable_count: int
    gross_pool: Decimal
    ineligibles: list[LineItem]
    total_ineligible: Decimal
    eligible_pool: Decimal
    concentration_excess: list[LineItem]
    total_concentration_excess: Decimal
    net_eligible_pool: Decimal
    advance_rate: Decimal
    advance_rate_citation: Citation | None
    advanced_amount: Decimal
    reserves: list[LineItem]
    total_reserves: Decimal
    borrowing_base: Decimal
    facility_limit: Decimal | None
    facility_limit_citation: Citation | None
    available_borrowing_base: Decimal  # min(BB, facility limit)
    outstanding_loans: Decimal
    availability: Decimal  # may be negative
    deficiency: bool
    deficiency_amount: Decimal


@dataclass
class EngineResult:
    certificate: Certificate
    audit: pd.DataFrame

    def to_bytes(self) -> bytes:
        """Canonical serialisation used for determinism checks."""
        cert = self.certificate.model_dump_json(indent=2).encode()
        audit = self.audit.to_csv(index=False, lineterminator="\n").encode()
        return cert + b"\n---\n" + audit


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _cite(rule) -> Citation:
    return Citation(page=rule.source.page, section=rule.source.section, quote=rule.source.quote)


def tape_fingerprint(tape: pd.DataFrame) -> str:
    cols = sorted(tape.columns)
    data = tape[cols].sort_values("receivable_id").to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(data.encode()).hexdigest()


def rules_fingerprint(rules: RuleSet) -> str:
    return hashlib.sha256(rules.model_dump_json().encode()).hexdigest()


def derive_dpd(tape: pd.DataFrame, as_of_date: date) -> pd.Series:
    due = pd.to_datetime(tape["due_date"])
    dpd = (pd.Timestamp(as_of_date) - due).dt.days
    return dpd.clip(lower=0).astype("Int64")


def prepare_tape(tape: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
    """Validate a canonical tape and normalise dtypes for the engine."""
    missing = [c for c in REQUIRED_FIELDS if c not in tape.columns]
    if missing:
        raise EngineError(f"tape is missing required fields: {missing}")
    df = tape.copy()
    for c in REQUIRED_FIELDS:
        if df[c].isna().any():
            raise EngineError(f"field '{c}' has {int(df[c].isna().sum())} null value(s)")
    df["receivable_id"] = df["receivable_id"].astype(str)
    df["obligor_id"] = df["obligor_id"].astype(str)
    dupes = df["receivable_id"][df["receivable_id"].duplicated()].unique().tolist()
    if dupes:
        raise EngineError(f"duplicate receivable_id(s): {dupes[:5]}")
    if "days_past_due" not in df.columns or df["days_past_due"].isna().all():
        if "due_date" not in df.columns:
            raise EngineError("tape needs either days_past_due or due_date")
        df["days_past_due"] = derive_dpd(df, as_of_date)
    for c in ("invoice_date", "due_date"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    if "obligor_country" in df.columns:
        df["obligor_country"] = df["obligor_country"].astype("string").str.upper()
    df["_bal"] = [cents(float(b)) for b in df["balance"]]
    return df.sort_values("receivable_id", kind="stable").reset_index(drop=True)


def _coerce(field: str, value):
    """Coerce a rule value to something comparable with the tape column."""
    if isinstance(value, list):
        return [_coerce(field, v) for v in value]
    if field in ("invoice_date", "due_date"):
        return pd.Timestamp(value)
    if field == "obligor_country" and isinstance(value, str):
        return value.upper()
    return value


def exclude_mask(df: pd.DataFrame, rule: ExcludeIf) -> pd.Series:
    if rule.field not in df.columns:
        raise EngineError(f"rule {rule.id}: tape has no field '{rule.field}'")
    col = df[rule.field]
    v = _coerce(rule.field, rule.value)
    ops = {
        ">": lambda: col > v,
        ">=": lambda: col >= v,
        "<": lambda: col < v,
        "<=": lambda: col <= v,
        "==": lambda: col == v,
        "!=": lambda: col != v,
        "in": lambda: col.isin(v),
        "not_in": lambda: ~col.isin(v) & col.notna(),
    }
    return ops[rule.op]().fillna(False).astype(bool)


def cross_age_mask(df: pd.DataFrame, rule: CrossAge) -> tuple[pd.Series, dict[str, Decimal]]:
    """Rows belonging to cross-aged groups, plus the past-due share per hit group."""
    hit_groups: dict[str, Decimal] = {}
    for key, g in df.groupby(rule.group_by, sort=True):
        total = sum(g["_bal"], ZERO)
        if total <= 0:
            continue
        aged = sum(g.loc[g["days_past_due"] > rule.dpd_gt, "_bal"], ZERO)
        share = aged / total
        if share > rule.threshold_pct:
            hit_groups[str(key)] = share
    mask = df[rule.group_by].astype(str).isin(hit_groups.keys())
    return mask, hit_groups


def _describe_exclusion(rule: ExcludeIf) -> str:
    return f"{rule.field} {rule.op} {rule.value}"


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------


def compute(
    tape: pd.DataFrame,
    rules: RuleSet,
    as_of_date: date,
    outstanding_loans: Decimal | float | int = 0,
) -> EngineResult:
    df = prepare_tape(tape, as_of_date)
    outstanding = cents(outstanding_loans)
    audit: list[dict] = []

    # 1. Gross pool --------------------------------------------------------
    gross = sum(df["_bal"], ZERO)

    # 2. Ineligibles: exclude_if then cross_age ----------------------------
    hits: list[tuple] = []  # (rule, mask, reason_fn)
    for r in rules.of_type("exclude_if"):
        reason = _describe_exclusion(r)
        hits.append((r, exclude_mask(df, r), lambda row, reason=reason: reason))
    for r in rules.of_type("cross_age"):
        mask, shares = cross_age_mask(df, r)
        hits.append(
            (
                r,
                mask,
                lambda row, r=r, shares=shares: (
                    f"cross-aged {r.group_by}={row[r.group_by]}: "
                    f"{shares[str(row[r.group_by])]:.2%} of balance > {r.dpd_gt} DPD "
                    f"(threshold {r.threshold_pct:.2%})"
                ),
            )
        )

    excluded = pd.Series(False, index=df.index)
    ineligibles: list[LineItem] = []
    for rule, mask, reason_fn in hits:
        primary = mask & ~excluded
        amount = sum(df.loc[primary, "_bal"], ZERO)
        ineligibles.append(
            LineItem(
                rule_id=rule.id,
                rule_type=rule.type,
                description=rule.description,
                amount=amount,
                row_count=int(primary.sum()),
                citation=_cite(rule),
            )
        )
        for idx in df.index[mask]:
            row = df.loc[idx]
            is_primary = bool(primary[idx])
            audit.append(
                {
                    "receivable_id": row["receivable_id"],
                    "group": f"obligor_id={row['obligor_id']}",
                    "rule_id": rule.id,
                    "rule_type": rule.type,
                    "amount_excluded": row["_bal"] if is_primary else ZERO,
                    "is_primary": is_primary,
                    "reason": reason_fn(row) + ("" if is_primary else " (already excluded)"),
                    **_cite(rule).model_dump(),
                }
            )
        excluded |= mask
    total_ineligible = sum((li.amount for li in ineligibles), ZERO)

    # 3. Eligible pool ------------------------------------------------------
    eligible_df = df.loc[~excluded]
    eligible = gross - total_ineligible

    # 4. Concentration excess (single pass vs. the step-3 eligible pool) -----
    conc_items: list[LineItem] = []
    for r in rules.of_type("concentration_cap"):
        cap = cents(r.max_pct * eligible)
        rule_total = ZERO
        n_groups = 0
        for key, g in eligible_df.groupby(r.group_by, sort=True):
            g_bal = sum(g["_bal"], ZERO)
            excess = g_bal - cap
            if excess > 0:
                rule_total += excess
                n_groups += 1
                audit.append(
                    {
                        "receivable_id": "",
                        "group": f"{r.group_by}={key}",
                        "rule_id": r.id,
                        "rule_type": r.type,
                        "amount_excluded": excess,
                        "is_primary": True,
                        "reason": (
                            f"{r.group_by}={key} eligible balance {g_bal:,.2f} exceeds cap "
                            f"{r.max_pct:.2%} x {eligible:,.2f} = {cap:,.2f}"
                        ),
                        **_cite(r).model_dump(),
                    }
                )
        conc_items.append(
            LineItem(
                rule_id=r.id,
                rule_type=r.type,
                description=r.description,
                amount=rule_total,
                row_count=n_groups,
                citation=_cite(r),
            )
        )
    total_conc = sum((li.amount for li in conc_items), ZERO)
    net_eligible = eligible - total_conc

    # 5. Borrowing base ----------------------------------------------------
    ar_rules = rules.of_type("advance_rate")
    if not ar_rules:
        raise EngineError("rule set has no advance_rate rule")
    ar: AdvanceRate = ar_rules[0]
    advanced = cents(ar.value * net_eligible)

    reserve_items: list[LineItem] = []
    for r in rules.of_type("reserve"):
        r: Reserve
        amt = cents(r.amount) if r.amount is not None else cents(r.pct * net_eligible)
        reserve_items.append(
            LineItem(rule_id=r.id, rule_type=r.type, description=r.description, amount=amt, citation=_cite(r))
        )
    total_reserves = sum((li.amount for li in reserve_items), ZERO)
    bb = max(advanced - total_reserves, ZERO)

    # 6. Availability ------------------------------------------------------
    fl_rules = rules.of_type("facility_limit")
    fl: FacilityLimit | None = fl_rules[0] if fl_rules else None
    limit = cents(fl.amount) if fl else None
    available_bb = min(bb, limit) if limit is not None else bb
    availability = available_bb - outstanding
    deficiency = outstanding > available_bb

    cert = Certificate(
        deal_name=rules.deal_name,
        as_of_date=as_of_date,
        tape_sha256=tape_fingerprint(tape),
        rules_sha256=rules_fingerprint(rules),
        receivable_count=len(df),
        gross_pool=gross,
        ineligibles=ineligibles,
        total_ineligible=total_ineligible,
        eligible_pool=eligible,
        concentration_excess=conc_items,
        total_concentration_excess=total_conc,
        net_eligible_pool=net_eligible,
        advance_rate=ar.value,
        advance_rate_citation=_cite(ar),
        advanced_amount=advanced,
        reserves=reserve_items,
        total_reserves=total_reserves,
        borrowing_base=bb,
        facility_limit=limit,
        facility_limit_citation=_cite(fl) if fl else None,
        available_borrowing_base=available_bb,
        outstanding_loans=outstanding,
        availability=availability,
        deficiency=deficiency,
        deficiency_amount=max(outstanding - available_bb, ZERO),
    )

    audit_df = pd.DataFrame(audit, columns=AUDIT_COLUMNS)
    rule_order = {r.id: i for i, r in enumerate(rules.rules)}
    audit_df["_order"] = audit_df["rule_id"].map(rule_order)
    audit_df = (
        audit_df.sort_values(["_order", "receivable_id", "group"], kind="stable")
        .drop(columns="_order")
        .reset_index(drop=True)
    )
    return EngineResult(certificate=cert, audit=audit_df)


def summary(cert: Certificate) -> dict[str, str]:
    """Compact, JSON-friendly headline numbers (used by ground truth + eval)."""
    return {
                "gross_pool": str(cert.gross_pool),
                "total_ineligible": str(cert.total_ineligible),
                "eligible_pool": str(cert.eligible_pool),
                "total_concentration_excess": str(cert.total_concentration_excess),
                "net_eligible_pool": str(cert.net_eligible_pool),
                "advanced_amount": str(cert.advanced_amount),
                "total_reserves": str(cert.total_reserves),
                "borrowing_base": str(cert.borrowing_base),
                "available_borrowing_base": str(cert.available_borrowing_base),
                "outstanding_loans": str(cert.outstanding_loans),
                "availability": str(cert.availability),
                "deficiency": cert.deficiency,
            }
