"""Generate the synthetic deals: messy tapes, credit-agreement PDFs, ground truth.

    python -m data_gen.generate

Writes ``data_gen/deals/<deal>/`` with:

* ``tape.csv`` / ``tape.xlsx``  messy tape as a borrower would send it
* ``tape_canonical.csv``        the same rows in the canonical schema (truth)
* ``agreement.pdf``             mock credit agreement
* ``rules.json``                hand-written ground-truth rules (also the
                                "cached" extraction used by the no-API-key demo)
* ``ground_truth.json``         expected rules, header mapping and headline
                                numbers computed by the engine

Everything is seeded; re-running produces identical files (the PDFs embed a
fixed creation date).
"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from basecheck.engine import compute, summary  # noqa: E402
from basecheck.pdftext import normalize, page_texts  # noqa: E402
from basecheck.schema import CANONICAL_FIELDS, RuleSet  # noqa: E402
from data_gen.agreements import DEALS, DealSpec  # noqa: E402

AS_OF = date(2026, 11, 30)
OUT = ROOT / "deals"

N_OBLIGORS = 150
N_RECEIVABLES = 2000

_NAME_A = [
    "Atlas", "Beacon", "Cedar", "Delta", "Evergreen", "Falcon", "Granite", "Harbor", "Iron", "Juniper",
    "Keystone", "Lakeside", "Summit", "Northwind", "Oakridge", "Pinnacle", "Quarry", "Redwood", "Silverline",
    "Tidewater", "Union", "Vanguard", "Westfield", "Yellowstone", "Zenith", "Bluestem", "Copperhead", "Driftwood",
]
_NAME_B = [
    "Logistics", "Foods", "Medical Supply", "Industrial", "Packaging", "Freight", "Builders", "Electric",
    "Distribution", "Pharma", "Textiles", "Auto Parts", "Chemicals", "Hardware", "Marine", "Energy",
]
_SUFFIX = ["Inc.", "LLC", "Corp.", "Co.", "Holdings, Inc.", "Group LLC"]
_FOREIGN = ["CA", "CA", "CA", "MX", "MX", "GB", "GB", "DE", "BR", "CN", "IN"]
_GOV_NAMES = ["City of Riverton", "State of Franklin Dept. of Transportation", "Lakeshore County Public Works"]


# --------------------------------------------------------------------------
# Canonical tape
# --------------------------------------------------------------------------


def make_obligors(rng: np.random.Generator) -> pd.DataFrame:
    names: set[str] = set()
    rows = []
    for i in range(1, N_OBLIGORS + 1):
        while True:
            n = f"{rng.choice(_NAME_A)} {rng.choice(_NAME_B)} {rng.choice(_SUFFIX)}"
            if n not in names:
                names.add(n)
                break
        rows.append(
            {
                "obligor_id": f"OBL-{i:04d}",
                "obligor_name": n,
                "obligor_country": "US",
                "is_affiliate": False,
                "is_government": False,
                "weight": float(rng.lognormal(0, 0.9)),
            }
        )
    ob = pd.DataFrame(rows)
    # Planted edge cases ---------------------------------------------------
    ob.loc[0, ["obligor_name"]] = ["Meridian Freight Logistics Inc."]  # the ~14% obligor
    ob.loc[1, ["obligor_name"]] = ["Quarry Ridge Builders LLC"]  # cross-aged (~60% > 90 DPD)
    ob.loc[2, ["obligor_name"]] = ["Silverline Textiles Corp."]  # ~30% > 90 DPD (cross-aged only at 25%)
    for i in (3, 4):  # affiliates of the originator
        ob.loc[i, "is_affiliate"] = True
    ob.loc[3, "obligor_name"] = "Originator Services Affiliate LLC"
    for j, i in enumerate((5, 6, 7)):  # government obligors
        ob.loc[i, "is_government"] = True
        ob.loc[i, "obligor_name"] = _GOV_NAMES[j]
    foreign_idx = rng.choice(np.arange(10, N_OBLIGORS), size=len(_FOREIGN), replace=False)
    for i, c in zip(sorted(foreign_idx), _FOREIGN):
        ob.loc[i, "obligor_country"] = c
    return ob


def _dpd_bucket(rng: np.random.Generator) -> int:
    u = rng.random()
    if u < 0.80:
        return 0
    if u < 0.89:
        return int(rng.integers(1, 31))
    if u < 0.94:
        return int(rng.integers(31, 61))
    if u < 0.97:
        return int(rng.integers(61, 91))
    return int(rng.integers(91, 181))


def make_tape(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ob = make_obligors(rng)
    big, xaged, half_aged = "OBL-0001", "OBL-0002", "OBL-0003"

    # Assign receivables to obligors: fixed counts for planted ones, weighted rest.
    fixed = {big: 70, xaged: 18, half_aged: 20}
    rest = ob[~ob.obligor_id.isin(fixed)]
    p = rest.weight / rest.weight.sum()
    n_rest = N_RECEIVABLES - sum(fixed.values())
    assigned = list(rng.choice(rest.obligor_id.to_numpy(), size=n_rest, p=p.to_numpy()))
    for k, n in fixed.items():
        assigned += [k] * n
    assigned = list(rng.permutation(assigned))

    bal = rng.lognormal(mean=np.log(9000), sigma=0.85, size=N_RECEIVABLES)
    bal = np.clip(bal, 150, 180_000)
    df = pd.DataFrame({"obligor_id": assigned, "balance": bal})
    # three jumbo invoices (only Deal A has a max-balance criterion)
    jumbo_rows = df.index[(df.obligor_id != big) & (df.obligor_id != xaged)][:3]
    df.loc[jumbo_rows, "balance"] = [262_500.0, 310_000.0, 275_250.0]

    # Scale the big obligor to ~14% of the gross pool.
    others = df.loc[df.obligor_id != big, "balance"].sum()
    target = 0.14 / 0.86 * others
    m = df.obligor_id == big
    df.loc[m, "balance"] = df.loc[m, "balance"] / df.loc[m, "balance"].sum() * target
    df["balance"] = df["balance"].round(2)

    # Days past due
    df["days_past_due"] = [_dpd_bucket(rng) for _ in range(len(df))]
    df.loc[m, "days_past_due"] = np.minimum(df.loc[m, "days_past_due"], 45)  # big obligor pays on time
    for oid, share in ((xaged, 0.60), (half_aged, 0.30)):
        idx = df.index[df.obligor_id == oid]
        df.loc[idx, "days_past_due"] = rng.integers(0, 25, size=len(idx))
        total = df.loc[idx, "balance"].sum()
        running = 0.0
        for i in idx:
            if running >= share * total:
                break
            df.loc[i, "days_past_due"] = int(rng.integers(95, 160))
            running += df.loc[i, "balance"]

    # Dates consistent with DPD at the as-of date.
    terms = rng.choice([30, 45, 60], size=len(df))
    due = []
    for d in df["days_past_due"]:
        if d > 0:
            due.append(AS_OF - timedelta(days=int(d)))
        else:
            due.append(AS_OF + timedelta(days=int(rng.integers(0, 60))))
    df["due_date"] = due
    df["invoice_date"] = [dd - timedelta(days=int(t)) for dd, t in zip(due, terms)]

    df = df.merge(ob.drop(columns="weight"), on="obligor_id", how="left")
    df = df.sort_values(["invoice_date", "obligor_id"], kind="stable").reset_index(drop=True)
    df["receivable_id"] = [f"INV-{seed % 100:02d}{i:05d}" for i in range(1, len(df) + 1)]
    return df[list(CANONICAL_FIELDS)]


# --------------------------------------------------------------------------
# Messy tape variants
# --------------------------------------------------------------------------

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _us(d: date) -> str:
    return f"{d.month:02d}/{d.day:02d}/{d.year}"


def _dmy(d: date) -> str:
    return f"{d.day:02d}-{_MONTHS[d.month - 1]}-{d.year}"


def messy_a(df: pd.DataFrame, path: Path) -> dict[str, str]:
    """CSV: title row, '$1,234.56' balances, US dates, Y/N flags, trailing blanks."""
    mapping = {
        "Invoice #": "receivable_id",
        "Customer ID": "obligor_id",
        "Customer Name": "obligor_name",
        "Outstanding Bal.": "balance",
        "Inv Date": "invoice_date",
        "Due Date": "due_date",
        "DPD": "days_past_due",
        "Country": "obligor_country",
        "Affiliate?": "is_affiliate",
        "Govt Entity": "is_government",
    }
    out = pd.DataFrame(
        {
            "Invoice #": df.receivable_id,
            "Customer ID": df.obligor_id,
            "Customer Name": df.obligor_name,
            "Outstanding Bal.": [f"${b:,.2f}" for b in df.balance],
            "Inv Date": [_us(d) for d in df.invoice_date],
            "Due Date": [_us(d) for d in df.due_date],
            "DPD": df.days_past_due,
            "Country": df.obligor_country,
            "Affiliate?": np.where(df.is_affiliate, "Y", "N"),
            "Govt Entity": np.where(df.is_government, "Y", "N"),
        }
    )
    body = out.to_csv(index=False, lineterminator="\n")
    ncols = len(out.columns)
    title = f"Meridian Receivables Funding LLC - Receivables Aging as of {_us(AS_OF)}" + "," * (ncols - 1) + "\n"
    blanks = ("," * (ncols - 1) + "\n") * 3
    path.write_text(title + body + blanks, encoding="utf-8", newline="")
    return mapping


def messy_b(df: pd.DataFrame, path: Path) -> dict[str, str]:
    """XLSX: two title rows, snake-ish headers, mixed date formats, no DPD column."""
    mapping = {
        "receivable_ref": "receivable_id",
        "debtor_code": "obligor_id",
        "debtor": "obligor_name",
        "balance_usd": "balance",
        "invoice_dt": "invoice_date",
        "maturity_dt": "due_date",
        "ctry": "obligor_country",
        "related_party": "is_affiliate",
        "public_sector": "is_government",
    }
    fmt = [d.isoformat() if i % 3 else _dmy(d) for i, d in enumerate(df.invoice_date)]
    out = pd.DataFrame(
        {
            "receivable_ref": df.receivable_id,
            "debtor_code": df.obligor_id,
            "debtor": df.obligor_name,
            "balance_usd": df.balance.astype(float),
            "invoice_dt": fmt,
            "maturity_dt": [d.isoformat() if i % 4 else _us(d) for i, d in enumerate(df.due_date)],
            "ctry": df.obligor_country.str.lower(),
            "related_party": np.where(df.is_affiliate, "Yes", "No"),
            "public_sector": np.where(df.is_government, "Yes", "No"),
        }
    )
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame([["Harbor Point Receivables I, LLC"], [f"Portfolio tape - cut-off {AS_OF.isoformat()}"]]).to_excel(
            xw, sheet_name="Tape", index=False, header=False, startrow=0
        )
        out.to_excel(xw, sheet_name="Tape", index=False, startrow=3)
        pd.DataFrame([[None] * len(out.columns)] * 2).to_excel(
            xw, sheet_name="Tape", index=False, header=False, startrow=4 + len(out)
        )
    _freeze_xlsx(path)
    return mapping


def _freeze_xlsx(path: Path) -> None:
    """Pin the timestamps openpyxl embeds so regenerated files are byte-identical."""
    import re
    import zipfile

    with zipfile.ZipFile(path) as z:
        items = [(i.filename, z.read(i.filename)) for i in z.infolist()]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in items:
            if name == "docProps/core.xml":
                data = re.sub(rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", b"2026-11-30T00:00:00Z", data)
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 30, 0, 0, 0))
            info.create_system = 0  # zipfile records the host OS; pin it so Windows and Linux agree
            info.external_attr = 0
            z.writestr(info, data, zipfile.ZIP_DEFLATED)


def messy_c(df: pd.DataFrame, path: Path) -> dict[str, str]:
    """CSV: terse headers ('Amt'), three date formats, TRUE/FALSE/1/0 flags."""
    mapping = {
        "Ref": "receivable_id",
        "Acct": "obligor_id",
        "Name": "obligor_name",
        "Amt": "balance",
        "Issued": "invoice_date",
        "Due": "due_date",
        "Days Late": "days_past_due",
        "Cty": "obligor_country",
        "Interco": "is_affiliate",
        "Gov": "is_government",
    }
    fmts = [lambda d: d.isoformat(), _us, _dmy]
    out = pd.DataFrame(
        {
            "Ref": df.receivable_id,
            "Acct": df.obligor_id,
            "Name": df.obligor_name,
            "Amt": [f"{b:,.2f}" for b in df.balance],
            "Issued": [fmts[i % 3](d) for i, d in enumerate(df.invoice_date)],
            "Due": [fmts[(i + 1) % 3](d) for i, d in enumerate(df.due_date)],
            "Days Late": df.days_past_due,
            "Cty": df.obligor_country,
            "Interco": [("TRUE" if a else "FALSE") if i % 2 else ("1" if a else "0") for i, a in enumerate(df.is_affiliate)],
            "Gov": np.where(df.is_government, "TRUE", "FALSE"),
        }
    )
    body = out.to_csv(index=False, lineterminator="\n")
    ncols = len(out.columns)
    title = "COBALT TRADE FINANCE SPV - A/R DETAIL" + "," * (ncols - 1) + "\n"
    sub = f"Run date: {AS_OF.isoformat()}" + "," * (ncols - 1) + "\n"
    blanks = ("," * (ncols - 1) + "\n") * 2
    path.write_text(title + sub + body + blanks, encoding="utf-8", newline="")
    return mapping


MESSY = {"deal_a": messy_a, "deal_b": messy_b, "deal_c": messy_c}
SEEDS = {"deal_a": 11, "deal_b": 22, "deal_c": 33}


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------


def write_pdf(d: DealSpec, path: Path) -> None:
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    styles = {
        "t": ParagraphStyle("t", fontName="Times-Bold", fontSize=12.5, leading=16, alignment=TA_CENTER, spaceAfter=10),
        "h": ParagraphStyle("h", fontName="Times-Bold", fontSize=11, leading=14, spaceBefore=8, spaceAfter=6),
        "p": ParagraphStyle("p", fontName="Times-Roman", fontSize=10.5, leading=13.5, alignment=TA_JUSTIFY, spaceAfter=7),
    }

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Times-Roman", 9)
        canvas.drawCentredString(LETTER[0] / 2, 0.6 * inch, f"{d.borrower} - Credit Agreement - Page {doc.page}")
        canvas.restoreState()

    story = []
    for i, page in enumerate(d.pages):
        if i:
            story.append(PageBreak())
        for style, text in page:
            story.append(Paragraph(text.replace("&", "&amp;"), styles[style]))
        story.append(Spacer(1, 4))

    doc = SimpleDocTemplate(
        str(path),
        pagesize=LETTER,
        leftMargin=1 * inch,
        rightMargin=1 * inch,
        topMargin=0.9 * inch,
        bottomMargin=0.9 * inch,
        title=f"{d.deal_name} - Credit Agreement",
        author="basecheck synthetic data",
        creator="basecheck",
        invariant=1,  # deterministic bytes (fixed dates / ids)
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def check_citations(pdf: Path, rules: list[dict], n_pages: int) -> None:
    pages = [normalize(t) for t in page_texts(pdf)]
    if len(pages) != n_pages:
        raise AssertionError(f"{pdf}: expected {n_pages} pages, PDF has {len(pages)} (content overflowed a page)")
    for r in rules:
        s = r["source"]
        if normalize(s["quote"]) not in pages[s["page"] - 1]:
            raise AssertionError(f"{pdf.name}: quote for {r['id']} not found on page {s['page']}: {s['quote']!r}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def _json_default(o):
    if isinstance(o, Decimal):
        return str(o)
    if isinstance(o, date):
        return o.isoformat()
    raise TypeError(type(o))


def build_deal(d: DealSpec) -> dict:
    out = OUT / d.key
    out.mkdir(parents=True, exist_ok=True)

    tape = make_tape(SEEDS[d.key])
    tape.to_csv(out / "tape_canonical.csv", index=False, lineterminator="\n")
    mapping = MESSY[d.key](tape, out / d.tape_file)

    write_pdf(d, out / "agreement.pdf")
    check_citations(out / "agreement.pdf", d.rules, len(d.pages))

    ruleset = RuleSet.model_validate({"deal_name": d.deal_name, "rules": d.rules})
    (out / "rules.json").write_text(ruleset.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")

    result = compute(tape, ruleset, AS_OF, Decimal(d.outstanding_loans))
    cert = result.certificate
    gt = {
        "deal": d.key,
        "deal_name": d.deal_name,
        "tape_file": d.tape_file,
        "agreement_file": "agreement.pdf",
        "as_of_date": AS_OF.isoformat(),
        "outstanding_loans": d.outstanding_loans,
        "header_mapping": mapping,
        "expected_rules": json.loads(ruleset.model_dump_json())["rules"],
        "expected": summary(cert),
        "ineligibles_by_rule": {li.rule_id: str(li.amount) for li in cert.ineligibles},
        "concentration_by_rule": {li.rule_id: str(li.amount) for li in cert.concentration_excess},
    }
    (out / "ground_truth.json").write_text(json.dumps(gt, indent=2, default=_json_default) + "\n", encoding="utf-8", newline="\n")
    return gt


def main() -> None:
    for d in DEALS:
        gt = build_deal(d)
        e = gt["expected"]
        print(
            f"{d.key}: gross {Decimal(e['gross_pool']):>15,.2f}  eligible {Decimal(e['eligible_pool']):>15,.2f}  "
            f"conc {Decimal(e['total_concentration_excess']):>13,.2f}  BB {Decimal(e['borrowing_base']):>15,.2f}  "
            f"avail {Decimal(e['availability']):>15,.2f}  deficiency={e['deficiency']}"
        )


if __name__ == "__main__":
    main()
