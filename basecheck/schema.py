"""Canonical tape schema and the borrowing-base rule DSL.

Conventions
-----------
* All percentages are decimal fractions: 10% is ``0.10``. Validators reject
  values > 1 so an LLM that emits ``10`` instead of ``0.10`` fails validation
  (and is retried) rather than silently producing a 1000% cap.
* All money amounts are USD and parsed as ``Decimal``.
* Every rule carries an ``id`` and a ``source`` citation into the credit
  agreement (page + section + verbatim quote).
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# --------------------------------------------------------------------------
# Canonical tape schema
# --------------------------------------------------------------------------

#: canonical field -> logical type. Order is the canonical column order.
CANONICAL_FIELDS: dict[str, str] = {
    "receivable_id": "str",
    "obligor_id": "str",
    "obligor_name": "str",
    "balance": "money",
    "invoice_date": "date",
    "due_date": "date",
    "days_past_due": "int",
    "obligor_country": "str",
    "is_affiliate": "bool",
    "is_government": "bool",
}

#: Fields that must be present (non-null) on every row.
REQUIRED_FIELDS = ("receivable_id", "obligor_id", "balance")

#: Fields that may be absent from a tape because they can be derived.
DERIVABLE_FIELDS = ("days_past_due",)

FieldName = Literal[
    "receivable_id",
    "obligor_id",
    "obligor_name",
    "balance",
    "invoice_date",
    "due_date",
    "days_past_due",
    "obligor_country",
    "is_affiliate",
    "is_government",
]

GroupField = Literal["obligor_id", "obligor_country"]

# --------------------------------------------------------------------------
# Rule DSL
# --------------------------------------------------------------------------


class Source(BaseModel):
    """Citation into the credit agreement."""

    model_config = ConfigDict(extra="forbid")

    page: int = Field(ge=1, description="1-indexed PDF page number")
    section: str = Field(description="Section / clause reference, e.g. 'Section 1.01(c)'")
    quote: str = Field(min_length=10, description="Verbatim text copied from the PDF")


Fraction = Annotated[Decimal, Field(ge=0, le=1)]
Money = Annotated[Decimal, Field(ge=0)]
Scalar = Union[bool, int, float, str, date]


class _RuleBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_.\-]+$")
    description: str = ""
    source: Source


class ExcludeIf(_RuleBase):
    """Row-level exclusion: a receivable is ineligible if ``field op value``."""

    type: Literal["exclude_if"] = "exclude_if"
    field: FieldName
    op: Literal[">", ">=", "<", "<=", "==", "!=", "in", "not_in"]
    value: Union[Scalar, list[Scalar]]

    @model_validator(mode="after")
    def _check_value_shape(self) -> "ExcludeIf":
        is_list = isinstance(self.value, list)
        if self.op in ("in", "not_in") and not is_list:
            raise ValueError(f"op '{self.op}' requires a list value")
        if self.op not in ("in", "not_in") and is_list:
            raise ValueError(f"op '{self.op}' requires a scalar value")
        return self


class CrossAge(_RuleBase):
    """If > ``threshold_pct`` of a group's balance is more than ``dpd_gt`` days
    past due, the group's ENTIRE balance is ineligible."""

    type: Literal["cross_age"] = "cross_age"
    group_by: GroupField = "obligor_id"
    dpd_gt: int = Field(ge=0)
    threshold_pct: Fraction


class ConcentrationCap(_RuleBase):
    """Balance of any one group above ``max_pct`` x eligible pool is excess
    (partial exclusion: only the excess, not the whole group)."""

    type: Literal["concentration_cap"] = "concentration_cap"
    group_by: GroupField = "obligor_id"
    max_pct: Fraction
    basis: Literal["eligible_balance"] = "eligible_balance"


class AdvanceRate(_RuleBase):
    type: Literal["advance_rate"] = "advance_rate"
    value: Fraction


class Reserve(_RuleBase):
    """Either a fixed USD ``amount`` or a ``pct`` of the net eligible pool."""

    type: Literal["reserve"] = "reserve"
    amount: Money | None = None
    pct: Fraction | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> "Reserve":
        if (self.amount is None) == (self.pct is None):
            raise ValueError("reserve requires exactly one of 'amount' or 'pct'")
        return self


class FacilityLimit(_RuleBase):
    type: Literal["facility_limit"] = "facility_limit"
    amount: Money


Rule = Annotated[
    Union[ExcludeIf, CrossAge, ConcentrationCap, AdvanceRate, Reserve, FacilityLimit],
    Field(discriminator="type"),
]

RULE_TYPES = ("exclude_if", "cross_age", "concentration_cap", "advance_rate", "reserve", "facility_limit")


class RuleSet(BaseModel):
    """The full output of extraction: what ``rules.json`` contains."""

    model_config = ConfigDict(extra="forbid")

    deal_name: str = ""
    rules: list[Rule]

    @field_validator("rules")
    @classmethod
    def _check_rules(cls, rules: list) -> list:
        ids = [r.id for r in rules]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate rule ids: {dupes}")
        for singleton in ("advance_rate", "facility_limit"):
            if sum(r.type == singleton for r in rules) > 1:
                raise ValueError(f"at most one '{singleton}' rule is allowed")
        return rules

    def of_type(self, rule_type: str) -> list:
        return [r for r in self.rules if r.type == rule_type]
