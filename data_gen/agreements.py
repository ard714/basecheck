"""Mock credit agreements for the three synthetic deals.

Each agreement is a list of pages; each page is a list of ``(style, text)``
paragraphs. The ground-truth rules for each deal live next to the text and cite
it verbatim, so the generator can assert that every quote really is on the page
it claims to be (the same check ``basecheck.verify`` runs on LLM output).

Things that make the documents deliberately tricky:

* numbers in words-and-figures form: "ninety (90) days", "ten percent (10%)";
* defined terms used far from their definition ("Defaulted Receivable",
  "Approved Country" are defined in Article I, used in Section 5.01);
* qualitative criteria the DSL cannot express (true sale, valid invoice ...),
  which a good extractor must skip;
* Deal C has an amendment on the last page that overrides the concentration
  limit stated in Section 5.02.
"""
from __future__ import annotations

from dataclasses import dataclass, field

H = "h"  # heading
P = "p"  # body paragraph
T = "t"  # title


@dataclass
class DealSpec:
    key: str
    deal_name: str
    borrower: str
    agent: str
    date_text: str
    tape_file: str
    outstanding_loans: str
    # wording
    dpd_words: str
    dpd: int
    cross_words: str
    cross_pct: str
    conc_words: str
    conc_pct: str
    advance_words: str
    advance: str
    reserve_text: str  # full sentence describing the reserve
    reserve: dict  # {"amount": "..."} or {"pct": "..."}
    limit_words: str
    limit: str
    countries: list[str]
    country_text: str
    approved_country_defined: bool
    exclude_government: bool
    jumbo_words: str | None = None
    jumbo_limit: str | None = None
    amendment: dict | None = None
    pages: list = field(default_factory=list)
    rules: list = field(default_factory=list)


def _definitions_page(d: DealSpec) -> list:
    approved = (
        [
            (
                P,
                '"Approved Country" means each of '
                + d.country_text
                + ", and any other jurisdiction approved in writing by the Administrative Agent in its sole discretion.",
            )
        ]
        if d.approved_country_defined
        else []
    )
    return [
        (T, "RECEIVABLES FINANCING AND SECURITY AGREEMENT"),
        (
            P,
            f"dated as of {d.date_text}, among {d.borrower}, as Borrower, the Lenders from time to time party hereto, "
            f"and {d.agent}, as Administrative Agent.",
        ),
        (H, "ARTICLE I - DEFINITIONS"),
        (
            P,
            "Section 1.01 Defined Terms. As used in this Agreement, the following terms shall have the following meanings "
            "(such meanings to be equally applicable to both the singular and plural forms of the terms defined):",
        ),
        (
            P,
            '"Affiliate" means, as to any Person, any other Person that, directly or indirectly, controls, is controlled by '
            "or is under common control with such Person, including any officer, director or holder of ten percent (10%) or "
            "more of the Equity Interests of the Borrower or the Originator.",
        ),
        *approved,
        (
            P,
            '"Collections" means all cash collections and other cash proceeds of any Receivable, including all finance '
            "charges, if any, and all amounts received in respect of any Related Security.",
        ),
        (
            P,
            f'"Defaulted Receivable" means any Receivable as to which any payment, or part thereof, remains unpaid for more than '
            f"{d.dpd_words} days past the original due date for such payment.",
        ),
        (
            P,
            '"Eligible Receivable" means, at any time, a Receivable that satisfies each of the criteria set forth in '
            "Section 5.01 at such time.",
        ),
        (
            P,
            '"Governmental Authority" means the government of the United States or any other nation, or of any political '
            "subdivision thereof, whether state or local, and any agency, authority, instrumentality, regulatory body, court "
            "or other entity exercising executive, legislative, judicial or administrative functions of or pertaining to government.",
        ),
        (
            P,
            '"Obligor" means, with respect to any Receivable, the Person obligated to make payments in respect of such '
            "Receivable, together with each of its Affiliates, which shall be treated as a single Obligor for purposes of "
            "Section 5.02.",
        ),
        (
            P,
            '"Outstanding Balance" means, with respect to any Receivable at any time, the then outstanding principal amount '
            "thereof, excluding any finance charges, late fees or other similar amounts.",
        ),
    ]


def _facility_page(d: DealSpec) -> list:
    return [
        (
            P,
            '"Receivable" means any right to payment of a monetary obligation, whether constituting an account, chattel paper, '
            "instrument or general intangible, arising from the sale of goods or the rendering of services by the Originator "
            "in the ordinary course of its business.",
        ),
        (
            P,
            '"Reserves" means, at any time, the aggregate of the reserves established pursuant to Section 2.04, as the same may '
            "be adjusted from time to time by the Administrative Agent in its Permitted Discretion.",
        ),
        (H, "ARTICLE II - THE FACILITY"),
        (
            P,
            "Section 2.01 Commitments. Subject to the terms and conditions set forth herein, each Lender severally agrees to "
            "make revolving loans to the Borrower from time to time during the Availability Period in an aggregate principal "
            f"amount at any time outstanding not to exceed {d.limit_words} (the \"Facility Limit\").",
        ),
        (
            P,
            "Section 2.02 Borrowing Base. The \"Borrowing Base\" means, as of any date of determination, an amount equal to "
            "(a) the Advance Rate multiplied by the remainder of (i) the aggregate Outstanding Balance of all Eligible "
            "Receivables minus (ii) the Excess Concentration Amount, minus (b) the Reserves. "
            f"The \"Advance Rate\" shall be {d.advance_words}.",
        ),
        (
            P,
            "Section 2.03 Mandatory Prepayment. If at any time the aggregate principal amount of Loans outstanding exceeds the "
            "lesser of (a) the Facility Limit and (b) the Borrowing Base then in effect (a \"Borrowing Base Deficiency\"), the "
            "Borrower shall, within two (2) Business Days, prepay the Loans in an amount sufficient to eliminate such "
            "Borrowing Base Deficiency.",
        ),
        (P, "Section 2.04 Reserves. " + d.reserve_text),
        (
            P,
            "Section 2.05 Interest. Each Loan shall bear interest on the outstanding principal amount thereof at a rate per "
            "annum equal to Term SOFR for the applicable Interest Period plus the Applicable Margin of three and one-quarter "
            "percent (3.25%). Interest shall be payable monthly in arrears on each Settlement Date.",
        ),
    ]


def _covenants_page(d: DealSpec) -> list:
    return [
        (H, "ARTICLE III - CONDITIONS PRECEDENT"),
        (
            P,
            "Section 3.01 Conditions to Initial Loan. The obligation of each Lender to make its initial Loan is subject to "
            "the Administrative Agent's receipt of (a) this Agreement duly executed by each party hereto, (b) a certificate "
            "of the secretary of the Borrower certifying its organizational documents and resolutions, (c) a legal opinion "
            "of counsel to the Borrower in form and substance satisfactory to the Administrative Agent, and (d) a Borrowing "
            "Base Certificate dated as of the most recent Cut-Off Date.",
        ),
        (
            P,
            "Section 3.02 Conditions to Each Loan. The obligation of each Lender to make any Loan is subject to the conditions "
            "that (a) the representations and warranties in Article IV are true and correct in all material respects on such "
            "date, (b) no Event of Default or Unmatured Event of Default has occurred and is continuing, and (c) after giving "
            "effect to such Loan, no Borrowing Base Deficiency shall exist.",
        ),
        (H, "ARTICLE IV - REPRESENTATIONS AND REPORTING"),
        (
            P,
            "Section 4.01 Organization. The Borrower is a limited liability company duly organized, validly existing and in "
            "good standing under the laws of the State of Delaware, and has all requisite power and authority to own its "
            "properties and to carry on its business as now conducted.",
        ),
        (
            P,
            "Section 4.02 Borrowing Base Certificate. Not later than the fifteenth (15th) day of each calendar month, the "
            "Borrower shall deliver to the Administrative Agent a Borrowing Base Certificate, calculated as of the last day "
            "of the immediately preceding calendar month, together with a receivables tape listing each Receivable, its "
            "Obligor, its Outstanding Balance, its invoice date and its original due date.",
        ),
        (
            P,
            "Section 4.03 Audits. The Borrower shall permit the Administrative Agent or its designees, upon reasonable prior "
            "notice and during normal business hours, to conduct field examinations of the Receivables and the related books "
            "and records not more than two (2) times in any calendar year, or at any time while an Event of Default exists.",
        ),
    ]


def _eligibility_page(d: DealSpec) -> list:
    if d.approved_country_defined:
        country = "(c) the Obligor thereof is organized under the laws of, and has its chief executive office in, an Approved Country;"
    else:
        country = f"(c) the Obligor thereof is organized under the laws of, and has its chief executive office in, {d.country_text};"
    gov = (
        "(e) the Obligor thereof is not a Governmental Authority;"
        if d.exclude_government
        else "(e) if the Obligor thereof is a Governmental Authority, the Borrower has complied with all applicable assignment "
        "of claims statutes with respect thereto;"
    )
    jumbo = (
        [(P, f"(h) the Outstanding Balance thereof does not exceed {d.jumbo_words};")]
        if d.jumbo_words
        else []
    )
    last = "(i)" if d.jumbo_words else "(h)"
    return [
        (H, "ARTICLE V - ELIGIBILITY AND CONCENTRATION"),
        (
            P,
            "Section 5.01 Eligibility Criteria. A Receivable shall constitute an Eligible Receivable only if, as of the date "
            "of determination, each of the following criteria is satisfied:",
        ),
        (P, "(a) such Receivable is not a Defaulted Receivable;"),
        (P, "(b) the Obligor thereof is not an Affiliate of the Borrower or the Originator;"),
        (P, country),
        (
            P,
            f"(d) such Receivable is not owing by an Obligor as to which more than {d.cross_words} of the aggregate "
            "Outstanding Balance of all Receivables owing by such Obligor are Defaulted Receivables;",
        ),
        (P, gov),
        (
            P,
            "(f) such Receivable arises from a bona fide sale of goods or rendering of services, is evidenced by an invoice, "
            "and constitutes the legal, valid and binding obligation of the Obligor, enforceable in accordance with its terms;",
        ),
        (P, "(g) such Receivable is denominated and payable only in Dollars in the United States;"),
        *jumbo,
        (
            P,
            f"{last} the Borrower has good and marketable title to such Receivable, free and clear of any Lien other than "
            "Liens in favor of the Administrative Agent.",
        ),
    ]


def _concentration_page(d: DealSpec) -> list:
    return [
        (
            P,
            "Section 5.02 Concentration Limits. The \"Excess Concentration Amount\" means, as of any date of determination, "
            "the sum, for each Obligor, of the amount by which the aggregate Outstanding Balance of all Eligible Receivables "
            f"owing by such Obligor exceeds {d.conc_words} of the aggregate Outstanding Balance of all Eligible Receivables.",
        ),
        (
            P,
            "Section 5.03 Dilution. If any Receivable is reduced or cancelled as a result of any defective or rejected goods, "
            "any discount or credit, or any set-off by the Obligor, the Borrower shall be deemed to have received a Collection "
            "of such Receivable in the amount of such reduction or cancellation.",
        ),
        (H, "ARTICLE VI - EVENTS OF DEFAULT"),
        (
            P,
            "Section 6.01 Events of Default. Each of the following shall constitute an Event of Default: (a) the Borrower "
            "fails to pay any principal when due or any interest within three (3) Business Days after the same becomes due; "
            "(b) a Borrowing Base Deficiency is not cured within the time required by Section 2.03; (c) any representation "
            "made by the Borrower proves to have been incorrect in any material respect when made; (d) the Default Ratio "
            "for any three consecutive months exceeds five percent (5%); or (e) an Insolvency Event occurs with respect to "
            "the Borrower or the Originator.",
        ),
        (
            P,
            "Section 6.02 Remedies. Upon the occurrence of an Event of Default, the Administrative Agent may, and at the "
            "request of the Required Lenders shall, declare the Commitments terminated and all Loans immediately due and "
            "payable, without presentment, demand, protest or further notice of any kind.",
        ),
    ]


def _misc_page(d: DealSpec) -> list:
    out = [
        (H, "ARTICLE VII - MISCELLANEOUS"),
        (
            P,
            "Section 7.01 Amendments. No amendment or waiver of any provision of this Agreement shall be effective unless in "
            "writing and signed by the Borrower and the Required Lenders, and then such waiver or consent shall be effective "
            "only in the specific instance and for the specific purpose for which given.",
        ),
        (
            P,
            "Section 7.02 Governing Law. THIS AGREEMENT SHALL BE GOVERNED BY, AND CONSTRUED IN ACCORDANCE WITH, THE LAW OF "
            "THE STATE OF NEW YORK.",
        ),
        (
            P,
            "Section 7.03 Counterparts. This Agreement may be executed in counterparts, each of which shall constitute an "
            "original, but all of which when taken together shall constitute a single contract.",
        ),
        (P, "IN WITNESS WHEREOF, the parties hereto have caused this Agreement to be duly executed as of the date first above written."),
        (P, f"{d.borrower}, as Borrower. By: ______________________ Name: Title: Authorized Signatory"),
        (P, f"{d.agent}, as Administrative Agent and Lender. By: ______________________ Name: Title: Managing Director"),
    ]
    return out


def _amendment_page(d: DealSpec) -> list:
    a = d.amendment
    return [
        (T, "AMENDMENT NO. 1 TO RECEIVABLES FINANCING AND SECURITY AGREEMENT"),
        (
            P,
            f"This AMENDMENT NO. 1, dated as of {a['date_text']}, is entered into among {d.borrower}, as Borrower, the Lenders "
            f"party hereto and {d.agent}, as Administrative Agent, and amends the Receivables Financing and Security Agreement "
            f"dated as of {d.date_text} (the \"Agreement\").",
        ),
        (
            P,
            "1. Amendment to Section 5.02. Effective as of the Amendment Effective Date, Section 5.02 of the Agreement is hereby "
            f"amended by deleting the words \"{d.conc_words}\" and replacing them with the words \"{a['conc_words']}\".",
        ),
        (
            P,
            "2. No Other Amendments. Except as expressly amended hereby, the Agreement remains in full force and effect in "
            "accordance with its terms, and this Amendment shall not constitute a waiver of any Event of Default.",
        ),
        (
            P,
            "3. Conditions to Effectiveness. This Amendment shall become effective on the date (the \"Amendment Effective Date\") "
            "on which the Administrative Agent shall have received counterparts hereof duly executed by the Borrower and the "
            "Required Lenders and payment of an amendment fee of twenty-five thousand Dollars ($25,000).",
        ),
        (P, f"{d.borrower}, as Borrower. By: ______________________"),
        (P, f"{d.agent}, as Administrative Agent. By: ______________________"),
    ]


def build_pages(d: DealSpec) -> list[list[tuple[str, str]]]:
    pages = [
        _definitions_page(d),
        _facility_page(d),
        _covenants_page(d),
        _eligibility_page(d),
        _concentration_page(d),
        _misc_page(d),
    ]
    if d.amendment:
        pages[-1] = pages[-1] + _amendment_page(d)  # amendment bound in after the signature page
    return pages


def _src(page: int, section: str, quote: str) -> dict:
    return {"page": page, "section": section, "quote": quote}


def build_rules(d: DealSpec) -> list[dict]:
    """Hand-written ground-truth rules for a deal (pages are 1-indexed)."""
    rules: list[dict] = [
        {
            "id": "elig_defaulted",
            "type": "exclude_if",
            "description": "Defaulted Receivables (DPD above threshold) are ineligible",
            "field": "days_past_due",
            "op": ">",
            "value": d.dpd,
            "source": _src(
                1,
                "Section 1.01 \"Defaulted Receivable\"; Section 5.01(a)",
                f"remains unpaid for more than {d.dpd_words} days past the original due date",
            ),
        },
        {
            "id": "elig_affiliate",
            "type": "exclude_if",
            "description": "Affiliate obligors are ineligible",
            "field": "is_affiliate",
            "op": "==",
            "value": True,
            "source": _src(4, "Section 5.01(b)", "the Obligor thereof is not an Affiliate of the Borrower or the Originator"),
        },
        {
            "id": "elig_country",
            "type": "exclude_if",
            "description": "Obligor must be domiciled in an eligible jurisdiction",
            "field": "obligor_country",
            "op": "not_in",
            "value": d.countries,
            "source": (
                _src(1, "Section 1.01 \"Approved Country\"; Section 5.01(c)", '"Approved Country" means each of ' + d.country_text)
                if d.approved_country_defined
                else _src(4, "Section 5.01(c)", "has its chief executive office in, " + d.country_text)
            ),
        },
    ]
    if d.exclude_government:
        rules.append(
            {
                "id": "elig_government",
                "type": "exclude_if",
                "description": "Governmental Authority obligors are ineligible",
                "field": "is_government",
                "op": "==",
                "value": True,
                "source": _src(4, "Section 5.01(e)", "the Obligor thereof is not a Governmental Authority"),
            }
        )
    if d.jumbo_words:
        rules.append(
            {
                "id": "elig_max_balance",
                "type": "exclude_if",
                "description": "Receivables above the maximum balance are ineligible",
                "field": "balance",
                "op": ">",
                "value": float(d.jumbo_limit),
                "source": _src(4, "Section 5.01(h)", f"the Outstanding Balance thereof does not exceed {d.jumbo_words}"),
            }
        )
    rules.append(
        {
            "id": "cross_age",
            "type": "cross_age",
            "description": "Cross-aging: obligor's entire balance ineligible above the defaulted share threshold",
            "group_by": "obligor_id",
            "dpd_gt": d.dpd,
            "threshold_pct": d.cross_pct,
            "source": _src(
                4,
                "Section 5.01(d)",
                f"more than {d.cross_words} of the aggregate Outstanding Balance of all Receivables owing by such Obligor are Defaulted Receivables",
            ),
        }
    )
    if d.amendment:
        conc_src = _src(
            6,
            "Amendment No. 1, Section 1 (amending Section 5.02)",
            f"replacing them with the words \"{d.amendment['conc_words']}\"",
        )
        conc_pct = d.amendment["conc_pct"]
    else:
        conc_src = _src(5, "Section 5.02", f"owing by such Obligor exceeds {d.conc_words} of the aggregate Outstanding Balance")
        conc_pct = d.conc_pct
    rules += [
        {
            "id": "conc_obligor",
            "type": "concentration_cap",
            "description": "Single-obligor concentration limit",
            "group_by": "obligor_id",
            "max_pct": conc_pct,
            "basis": "eligible_balance",
            "source": conc_src,
        },
        {
            "id": "advance_rate",
            "type": "advance_rate",
            "description": "Advance Rate",
            "value": d.advance,
            "source": _src(2, "Section 2.02", f"The \"Advance Rate\" shall be {d.advance_words}"),
        },
        {
            "id": "reserve_dilution",
            "type": "reserve",
            "description": "Dilution Reserve",
            **{k: v for k, v in d.reserve.items() if k != "_quote"},
            "source": _src(2, "Section 2.04", d.reserve["_quote"]),
        },
        {
            "id": "facility_limit",
            "type": "facility_limit",
            "description": "Facility Limit",
            "amount": d.limit,
            "source": _src(2, "Section 2.01", f"not to exceed {d.limit_words} (the \"Facility Limit\")"),
        },
    ]
    return rules


DEALS: list[DealSpec] = [
    DealSpec(
        key="deal_a",
        deal_name="Meridian Receivables Funding",
        borrower="Meridian Receivables Funding LLC",
        agent="Northgate Capital Partners, L.P.",
        date_text="March 14, 2025",
        tape_file="tape.csv",
        outstanding_loans="15000000.00",
        dpd_words="ninety (90)",
        dpd=90,
        cross_words="fifty percent (50%)",
        cross_pct="0.50",
        conc_words="ten percent (10%)",
        conc_pct="0.10",
        advance_words="eighty-five percent (85%)",
        advance="0.85",
        reserve_text=(
            "The Administrative Agent shall maintain a dilution reserve in a fixed amount equal to five hundred thousand "
            "Dollars ($500,000) (the \"Dilution Reserve\"), which shall be deducted in calculating the Borrowing Base."
        ),
        reserve={"amount": "500000", "_quote": "a fixed amount equal to five hundred thousand Dollars ($500,000)"},
        limit_words="twenty-five million Dollars ($25,000,000)",
        limit="25000000",
        countries=["US", "CA"],
        country_text="the United States or Canada",
        approved_country_defined=False,
        exclude_government=True,
        jumbo_words="two hundred fifty thousand Dollars ($250,000)",
        jumbo_limit="250000",
    ),
    DealSpec(
        key="deal_b",
        deal_name="Harbor Point Receivables I",
        borrower="Harbor Point Receivables I, LLC",
        agent="Bluewater Credit Fund III, L.P.",
        date_text="August 2, 2024",
        tape_file="tape.xlsx",
        outstanding_loans="11500000.00",
        dpd_words="sixty (60)",
        dpd=60,
        cross_words="twenty-five percent (25%)",
        cross_pct="0.25",
        conc_words="fifteen percent (15%)",
        conc_pct="0.15",
        advance_words="eighty percent (80%)",
        advance="0.80",
        reserve_text=(
            "The Reserves shall include a dilution reserve equal to five percent (5%) of the aggregate Outstanding Balance "
            "of all Eligible Receivables minus the Excess Concentration Amount, as determined on each date of determination."
        ),
        reserve={
            "pct": "0.05",
            "_quote": "a dilution reserve equal to five percent (5%) of the aggregate Outstanding Balance of all Eligible Receivables minus the Excess Concentration Amount",
        },
        limit_words="twelve million Dollars ($12,000,000)",
        limit="12000000",
        countries=["US", "CA", "GB", "DE"],
        country_text="the United States, Canada, the United Kingdom and the Federal Republic of Germany",
        approved_country_defined=True,
        exclude_government=False,
    ),
    DealSpec(
        key="deal_c",
        deal_name="Cobalt Trade Finance SPV",
        borrower="Cobalt Trade Finance SPV LLC",
        agent="Ironbridge Specialty Lending, LLC",
        date_text="January 9, 2024",
        tape_file="tape.csv",
        outstanding_loans="21500000.00",
        dpd_words="ninety (90)",
        dpd=90,
        cross_words="thirty-five percent (35%)",
        cross_pct="0.35",
        conc_words="twelve and one-half percent (12.5%)",
        conc_pct="0.125",
        advance_words="ninety percent (90%)",
        advance="0.90",
        reserve_text=(
            "The Reserves shall include a reserve for accrued and unpaid servicing fees and expenses in a fixed amount of "
            "seven hundred fifty thousand Dollars ($750,000)."
        ),
        reserve={"amount": "750000", "_quote": "in a fixed amount of seven hundred fifty thousand Dollars ($750,000)"},
        limit_words="thirty million Dollars ($30,000,000)",
        limit="30000000",
        countries=["US"],
        country_text="the United States",
        approved_country_defined=False,
        exclude_government=True,
        amendment={
            "date_text": "June 30, 2025",
            "conc_words": "eight percent (8%)",
            "conc_pct": "0.08",
        },
    ),
]

for _d in DEALS:
    _d.pages = build_pages(_d)
    _d.rules = build_rules(_d)
