"""Certificate export: PDF (for signature) and XLSX (certificate + rules + audit).

Both are pure functions of the engine result and the rule set, so the same
inputs produce the same document. The PDF is byte-identical across runs
(reportlab ``invariant`` mode); the XLSX is identical in content.
"""
from __future__ import annotations

import io
from collections import Counter
from decimal import Decimal

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .engine import EngineResult
from .schema import RuleSet
from .verify import Verification
from .views import fmt_money, line_items, rule_params

MONEY_FMT = '"$"#,##0.00;[Red]-"$"#,##0.00'


def _overrides(rules: RuleSet, original: RuleSet | None) -> list[str]:
    if original is None:
        return []
    orig = {r.id: r for r in original.rules}
    out = []
    for r in rules.rules:
        o = orig.get(r.id)
        if o is None:
            out.append(f"{r.id}: added by analyst ({rule_params(r)})")
        elif o != r:
            out.append(f"{r.id}: {rule_params(o)}  ->  {rule_params(r)}")
    return out


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------


def certificate_pdf(
    result: EngineResult,
    rules: RuleSet,
    checks: dict[str, Verification] | None = None,
    original_rules: RuleSet | None = None,
    excluded_rule_ids: list[str] | None = None,
) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    c = result.certificate
    checks = checks or {}
    esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")  # noqa: E731
    body = ParagraphStyle("b", fontName="Helvetica", fontSize=8.5, leading=11)
    small = ParagraphStyle("s", parent=body, fontSize=7, leading=9, textColor=colors.HexColor("#555555"))
    h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=15, leading=19, spaceAfter=2)
    h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.5, leading=14, spaceBefore=10, spaceAfter=4)
    ink, grid, band = colors.HexColor("#191919"), colors.HexColor("#d0d4da"), colors.HexColor("#f4f6f9")

    story = [
        Paragraph("Borrowing Base Certificate", h1),
        Paragraph(f"<b>{esc(c.deal_name)}</b> &nbsp;·&nbsp; As of {c.as_of_date.isoformat()}", body),
        Paragraph(
            f"Tape SHA-256 {c.tape_sha256[:16]}… ({c.receivable_count:,} receivables) &nbsp;·&nbsp; "
            f"Rules SHA-256 {c.rules_sha256[:16]}…",
            small,
        ),
        Spacer(1, 8),
    ]

    if c.deficiency:
        box = Table(
            [[Paragraph(
                f"<b>BORROWING BASE DEFICIENCY:</b> outstanding loans {fmt_money(c.outstanding_loans)} exceed the "
                f"available borrowing base {fmt_money(c.available_borrowing_base)} by <b>{fmt_money(c.deficiency_amount)}</b>.",
                ParagraphStyle("d", parent=body, textColor=colors.HexColor("#9b1c1c")),
            )]],
            colWidths=[6.5 * inch],
        )
        box.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fdecec")),
            ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#dc3c3d")),
            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story += [box, Spacer(1, 6)]

    # Line items ---------------------------------------------------------
    story.append(Paragraph("Calculation", h2))
    li = line_items(c)
    totals = {"Gross pool", "Eligible pool", "Net eligible pool", "Borrowing base", "Availability"}
    rows = [[Paragraph("<b>Line</b>", body), Paragraph("<b>Amount (USD)</b>", body), Paragraph("<b>Source</b>", body)]]
    styles = []
    for i, r in enumerate(li.itertuples(), start=1):
        src = "" if pd.isna(r.page) else f"p.{int(r.page)} · {esc(r.section)}"
        bold = r.line in totals
        label = f"<b>{esc(r.line)}</b>" if bold else esc(r.line)
        amt = fmt_money(Decimal(str(r.amount)).quantize(Decimal("0.01")))
        rows.append([Paragraph(label, body), Paragraph(f"<b>{amt}</b>" if bold else amt, ParagraphStyle("r", parent=body, alignment=2)), Paragraph(src, small)])
        if bold:
            styles.append(("BACKGROUND", (0, i), (-1, i), band))
    t = Table(rows, colWidths=[3.3 * inch, 1.35 * inch, 1.85 * inch], repeatRows=1)
    t.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, ink),
        ("LINEBELOW", (0, 1), (-1, -1), 0.25, grid),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        *styles,
    ]))
    story.append(t)

    notes = _overrides(rules, original_rules)
    if notes or excluded_rule_ids:
        story.append(Paragraph("Analyst adjustments", h2))
        for n in notes:
            story.append(Paragraph(f"• Override: {esc(n)}", body))
        for rid in excluded_rule_ids or []:
            story.append(Paragraph(f"• Excluded from computation: {esc(rid)}", body))

    # Rules with citations ----------------------------------------------
    story.append(Paragraph("Rules applied and their sources", h2))
    rrows = [[Paragraph(f"<b>{h}</b>", body) for h in ("Rule", "Terms", "Citation")]]
    for r in rules.rules:
        v = checks.get(r.id)
        status = f"{v.status} ({v.score:.0f})" if v else "not verified"
        rrows.append([
            Paragraph(f"<b>{esc(r.id)}</b><br/>{esc(r.type)}", small),
            Paragraph(esc(rule_params(r)), small),
            Paragraph(f"p.{r.source.page} · {esc(r.source.section)} · {status}<br/><i>“{esc(r.source.quote)}”</i>", small),
        ])
    rt = Table(rrows, colWidths=[1.35 * inch, 2.0 * inch, 3.15 * inch], repeatRows=1)
    rt.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, ink), ("LINEBELOW", (0, 1), (-1, -1), 0.25, grid),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(rt)

    # Audit summary ------------------------------------------------------
    a = result.audit
    story.append(Paragraph("Exclusion summary", h2))
    counted = a[a.is_primary]
    by_rule = Counter(counted.rule_id)
    amt_by_rule = {rid: sum(g.amount_excluded, Decimal(0)) for rid, g in counted.groupby("rule_id")}
    srows = [[Paragraph(f"<b>{h}</b>", body) for h in ("Rule", "Rows / groups", "Amount excluded")]]
    for rid in [r.id for r in rules.rules if r.id in by_rule]:
        srows.append([Paragraph(esc(rid), body), Paragraph(f"{by_rule[rid]:,}", body), Paragraph(fmt_money(amt_by_rule[rid]), ParagraphStyle("r", parent=body, alignment=2))])
    st_ = Table(srows, colWidths=[3.3 * inch, 1.35 * inch, 1.85 * inch])
    st_.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, ink), ("LINEBELOW", (0, 1), (-1, -1), 0.25, grid)]))
    story += [st_, Paragraph("Row-level detail with citations: see the Audit sheet of the XLSX export.", small)]

    story.append(Spacer(1, 18))
    story.append(KeepTogether([
        Paragraph("Certification", h2),
        Paragraph(
            "The undersigned certifies that this Borrowing Base Certificate has been prepared in accordance with the "
            "credit agreement and that the information herein is true, correct and complete as of the date above.",
            body,
        ),
        Spacer(1, 22),
        Paragraph("By: ________________________________ &nbsp;&nbsp; Name / Title: ______________________ &nbsp;&nbsp; Date: __________", body),
    ]))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(0.75 * inch, 0.5 * inch, f"basecheck · {c.deal_name} · as of {c.as_of_date.isoformat()} · rules {c.rules_sha256[:12]}")
        canvas.drawRightString(LETTER[0] - 0.75 * inch, 0.5 * inch, f"Page {doc.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=LETTER, leftMargin=0.75 * inch, rightMargin=0.75 * inch, topMargin=0.7 * inch, bottomMargin=0.8 * inch,
        title=f"Borrowing Base Certificate - {c.deal_name}", author="basecheck", creator="basecheck", invariant=1,
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


# --------------------------------------------------------------------------
# XLSX
# --------------------------------------------------------------------------

_HEAD = Font(bold=True, color="FFFFFF")
_HEAD_FILL = PatternFill("solid", fgColor="1B64BE")
_BAND = PatternFill("solid", fgColor="EEF3FA")


def _sheet(ws, header: list[str], rows: list[list], widths: list[int], money_cols=(), wrap_cols=()) -> None:
    ws.append(header)
    for cell in ws[1]:
        cell.font, cell.fill = _HEAD, _HEAD_FILL
    for r in rows:
        ws.append(r)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    for col in money_cols:
        for (cell,) in ws.iter_rows(min_row=2, min_col=col, max_col=col):
            cell.number_format = MONEY_FMT
    for col in wrap_cols:
        for (cell,) in ws.iter_rows(min_row=2, min_col=col, max_col=col):
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def certificate_xlsx(
    result: EngineResult,
    rules: RuleSet,
    checks: dict[str, Verification] | None = None,
    original_rules: RuleSet | None = None,
) -> bytes:
    c = result.certificate
    checks = checks or {}
    wb = Workbook()

    ws = wb.active
    ws.title = "Certificate"
    ws.append(["Borrowing Base Certificate"])
    ws["A1"].font = Font(bold=True, size=14)
    for k, v in [
        ("Deal", c.deal_name), ("As of", c.as_of_date.isoformat()), ("Receivables", c.receivable_count),
        ("Tape SHA-256", c.tape_sha256), ("Rules SHA-256", c.rules_sha256),
        ("Deficiency", f"YES: {fmt_money(c.deficiency_amount)}" if c.deficiency else "No"),
    ]:
        ws.append([k, v])
    ws.append([])
    start = ws.max_row + 1
    li = line_items(c)
    ws.append(["Line", "Rule", "Amount (USD)", "Page", "Section", "Quote"])
    for cell in ws[start]:
        cell.font, cell.fill = _HEAD, _HEAD_FILL
    totals = {"Gross pool", "Eligible pool", "Net eligible pool", "Borrowing base", "Availability"}
    for r in li.itertuples():
        page = None if pd.isna(r.page) else int(r.page)
        ws.append([r.line, r.rule_id, Decimal(str(r.amount)), page, r.section, r.quote])
        row = ws.max_row
        ws.cell(row, 3).number_format = MONEY_FMT
        if r.line in totals:
            for col in range(1, 7):
                ws.cell(row, col).fill = _BAND
                ws.cell(row, col).font = Font(bold=True)
    for i, w in enumerate([44, 18, 18, 7, 30, 80], 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    notes = _overrides(rules, original_rules)
    if notes:
        ws.append([])
        ws.append(["Analyst overrides"])
        ws.cell(ws.max_row, 1).font = Font(bold=True)
        for n in notes:
            ws.append([n])

    _sheet(
        wb.create_sheet("Rules"),
        ["id", "type", "terms", "page", "section", "quote", "citation", "match"],
        [
            [r.id, r.type, rule_params(r), r.source.page, r.source.section, r.source.quote,
             checks[r.id].status if r.id in checks else "", checks[r.id].score if r.id in checks else None]
            for r in rules.rules
        ],
        [20, 18, 50, 7, 30, 80, 13, 8],
        wrap_cols=(6,),
    )

    a = result.audit
    _sheet(
        wb.create_sheet("Audit"),
        ["receivable_id", "group", "rule_id", "rule_type", "amount_excluded", "counted", "reason", "page", "section", "quote"],
        [[r.receivable_id, r.group, r.rule_id, r.rule_type, r.amount_excluded, bool(r.is_primary), r.reason, r.page, r.section, r.quote]
         for r in a.itertuples()],
        [16, 22, 18, 18, 16, 9, 60, 7, 26, 70],
        money_cols=(5,),
    )

    wb.properties.creator = "basecheck"
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
