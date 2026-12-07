"""basecheck - auditable borrowing-base certificates.

    streamlit run app.py

Works without an API key ("cached mode"): demo deals use their pre-extracted
rules.json and headers are mapped with the deterministic fuzzy matcher.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from pydantic import ValidationError

from basecheck.engine import EngineError, compute
from basecheck.extract import dump_rules, extract_rules
from basecheck.ingest import IGNORE, HeaderMapping, IngestError, load_raw, map_headers, normalize
from basecheck.llm import LLMError, Usage, get_llm
from basecheck.pdftext import page_texts
from basecheck.report import certificate_pdf, certificate_xlsx
from basecheck.schema import CANONICAL_FIELDS, RuleSet
from basecheck.verify import Verification, highlight, match_quote, verify_rules
from basecheck.views import fmt_money, fmt_pct, line_items, rules_table, waterfall_steps

ROOT = Path(__file__).parent
DEALS_DIR = ROOT / "data_gen" / "deals"
BLUE, RED, CRITICAL = "#257de0", "#ec4647", "#dc3c3d"

st.set_page_config(page_title="basecheck", page_icon=":material/account_balance:", layout="wide")
st.markdown(
    """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 1rem;}
div[data-testid="stMetricValue"] {font-size: 1.45rem; font-variant-numeric: tabular-nums;}
.pdfpage {font-family: Georgia, serif; font-size: 0.86rem; line-height: 1.45; max-height: 460px;
          overflow-y: auto; padding: 0.8rem 1rem; border: 1px solid rgba(128,128,128,.35); border-radius: 6px;}
.pdfpage mark {background: #ffe08a; color: #191919; padding: 0 2px; border-radius: 2px;}
.small {font-size: 0.8rem; opacity: 0.75;}
</style>""",
    unsafe_allow_html=True,
)

S = st.session_state
LLM = get_llm()


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@st.cache_data(show_spinner=False)
def demo_deals() -> dict[str, dict]:
    out = {}
    for d in sorted(DEALS_DIR.iterdir()):
        gt = d / "ground_truth.json"
        if gt.exists():
            g = json.loads(gt.read_text(encoding="utf-8"))
            out[d.name] = g
    return out


def reset_deal(key: str, name: str, tape: bytes, tape_name: str, pdf: bytes, rules: RuleSet | None, info: str) -> None:
    for k in [k for k in S.keys() if k.startswith(("edit_", "map_", "use_"))]:
        del S[k]
    S.deal_key = key
    S.deal_name = name
    S.tape_bytes, S.tape_name, S.pdf_bytes = tape, tape_name, pdf
    S.pages = page_texts(pdf)
    S.raw = load_raw(tape, tape_name)
    usage = Usage()
    try:
        S.mapping = map_headers(S.raw, LLM, usage)
    except (IngestError, LLMError) as e:
        st.warning(f"LLM header mapping failed ({e}); fell back to fuzzy matching.")
        S.mapping = map_headers(S.raw, None)
    S.mapping_usage = usage
    set_rules(rules, info)


def set_rules(rules: RuleSet | None, info: str) -> None:
    S.rules_orig = rules
    S.rules = rules
    S.edited = set()
    S.rules_info = info
    if rules is not None:
        S.checks = verify_rules(rules, S.pages)
        S.included = {r.id: S.checks[r.id].ok for r in rules.rules}
    else:
        S.checks, S.included = {}, {}


def run_extraction() -> None:
    with st.spinner(f"Extracting rules with {LLM.model}..."):
        try:
            res = extract_rules(S.pdf_bytes, LLM, deal_name=S.deal_name)
        except LLMError as e:
            st.error(f"Extraction failed: {e}")
            return
    u = res.usage
    info = f"Extracted live by {LLM.model}: {u.calls} call(s), {u.latency_s:.1f}s, ${u.cost_usd:.3f}"
    if res.dropped:
        info += f"; {len(res.dropped)} invalid rule(s) dropped"
    S.dropped = res.dropped
    set_rules(res.ruleset, info)


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### basecheck")
    st.caption("Borrowing-base certificates where every number traces to a clause and a row.")
    if LLM:
        st.success(f"LLM: `{LLM.model}`", icon=":material/bolt:")
    else:
        st.info("Cached mode: no API key. Demo deals use pre-extracted rules.", icon=":material/inventory_2:")

    source = st.radio("Inputs", ["Demo deal", "Upload"], horizontal=True, label_visibility="collapsed")
    deals = demo_deals()
    if source == "Demo deal":
        deal = st.selectbox(
            "Demo deal",
            list(deals),
            index=list(deals).index("deal_c") if "deal_c" in deals else 0,
            format_func=lambda k: f"{deals[k]['deal_name']} ({k[-1].upper()})",
        )
        g = deals[deal]
        key = f"demo:{deal}"
        if S.get("deal_key") != key:
            d = DEALS_DIR / deal
            reset_deal(
                key,
                g["deal_name"],
                (d / g["tape_file"]).read_bytes(),
                g["tape_file"],
                (d / "agreement.pdf").read_bytes(),
                RuleSet.model_validate_json((d / "rules.json").read_text(encoding="utf-8")),
                "Cached rules.json (pre-extracted)",
            )
            S.as_of = date.fromisoformat(g["as_of_date"])
            S.outstanding = float(g["outstanding_loans"])
        if LLM and st.button("Re-extract rules with LLM", width="stretch"):
            run_extraction()
    else:
        tape_f = st.file_uploader("Loan / receivables tape", type=["csv", "xlsx"])
        pdf_f = st.file_uploader("Credit agreement", type=["pdf"])
        rules_f = st.file_uploader("rules.json (optional, skips extraction)", type=["json"])
        if tape_f and pdf_f:
            tb, pb = tape_f.getvalue(), pdf_f.getvalue()
            key = f"upload:{sha(tb)[:16]}:{sha(pb)[:16]}"
            if S.get("deal_key") != key:
                reset_deal(key, Path(pdf_f.name).stem, tb, tape_f.name, pb, None, "No rules yet")
            if rules_f is not None and S.get("rules_file") != sha(rules_f.getvalue()):
                try:
                    set_rules(RuleSet.model_validate_json(rules_f.getvalue()), f"Loaded {rules_f.name}")
                    S.rules_file = sha(rules_f.getvalue())
                except ValidationError as e:
                    st.error(f"Invalid rules.json: {e.error_count()} error(s)")
            if LLM and st.button("Extract rules with LLM", type="primary", width="stretch"):
                run_extraction()
            elif not LLM and S.get("rules") is None:
                st.warning("Set ANTHROPIC_API_KEY to extract rules, or upload a rules.json.")
        else:
            S.deal_key = None

    if S.get("deal_key"):
        S.as_of = st.date_input("As-of date", value=S.get("as_of", date.today()))
        S.outstanding = st.number_input(
            "Outstanding loans (USD)", min_value=0.0, value=float(S.get("outstanding", 0.0)), step=100_000.0, format="%.2f"
        )

if not S.get("deal_key"):
    st.markdown("## basecheck")
    st.write("Upload a tape and a credit agreement in the sidebar, or pick a demo deal.")
    st.stop()


# --------------------------------------------------------------------------
# Compute (every rerun: cheap and deterministic)
# --------------------------------------------------------------------------

tape_err = None
try:
    tape, ingest_warnings = normalize(S.raw, S.mapping, S.as_of)
except IngestError as e:
    tape, ingest_warnings, tape_err = None, [], str(e)

result, engine_err = None, None
active = None
if S.rules is not None and tape is not None:
    active = RuleSet(deal_name=S.rules.deal_name, rules=[r for r in S.rules.rules if S.included.get(r.id)])
    try:
        result = compute(tape, active, S.as_of, Decimal(str(S.outstanding)))
    except EngineError as e:
        engine_err = str(e)

st.markdown(f"## {S.deal_name}")
cert = result.certificate if result else None
meta = [f"As of **{S.as_of.isoformat()}**", f"Tape `{S.tape_name}`", S.rules_info]
if cert:
    meta += [f"tape sha `{cert.tape_sha256[:10]}`", f"rules sha `{cert.rules_sha256[:10]}`"]
st.caption("  ·  ".join(meta))

tab_map, tab_rules, tab_cert, tab_audit = st.tabs(["Mapping", "Rules", "Certificate", "Audit"])


# --------------------------------------------------------------------------
# Tab 1: Mapping
# --------------------------------------------------------------------------

with tab_map:
    st.markdown("#### Header mapping")
    st.caption(
        "Detected tape headers → canonical fields. "
        + ("Proposed by the LLM." if any(m.method == "llm" for m in S.mapping) else "Proposed by deterministic fuzzy matching (cached mode).")
        + " Edit any row; values are re-parsed deterministically."
    )
    samples = {h: ", ".join(map(str, S.raw.df[h].dropna().head(3))) for h in S.raw.df.columns}
    mdf = pd.DataFrame(
        [
            {"source": m.source, "samples": samples[m.source], "target": m.target, "confidence": m.confidence, "method": m.method}
            for m in S.mapping
        ]
    )
    edited = st.data_editor(
        mdf,
        key="map_editor",
        hide_index=True,
        width="stretch",
        disabled=["source", "samples", "confidence", "method"],
        column_config={
            "source": st.column_config.TextColumn("Tape header"),
            "samples": st.column_config.TextColumn("Sample values", width="large"),
            "target": st.column_config.SelectboxColumn("Canonical field", options=[*CANONICAL_FIELDS, IGNORE], required=True),
            "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
            "method": st.column_config.TextColumn("Source"),
        },
    )
    new_mapping = []
    for m, (_, row) in zip(S.mapping, edited.iterrows()):
        if row["target"] != m.target:
            m = HeaderMapping(source=m.source, target=row["target"], confidence=1.0, method="manual")
        new_mapping.append(m)
    targets = [m.target for m in new_mapping if m.target != IGNORE]
    dupes = sorted({t for t in targets if targets.count(t) > 1})
    if dupes:
        st.error(f"Each canonical field can be mapped once; duplicated: {', '.join(dupes)}")
    elif new_mapping != S.mapping:
        S.mapping = new_mapping
        st.rerun()

    u = S.get("mapping_usage")
    if u and u.calls:
        st.caption(f"LLM mapping: {u.calls} call(s), {u.latency_s:.1f}s, ${u.cost_usd:.4f}")
    if tape_err:
        st.error(tape_err)
    for w in ingest_warnings:
        st.caption(f"⚠ {w}")
    if S.raw.skipped_rows:
        st.caption(f"Header found on file row {S.raw.header_row + 1}.")
    if tape is not None:
        with st.expander(f"Normalized tape ({len(tape):,} rows)"):
            st.dataframe(tape, width="stretch", hide_index=True, height=320)


# --------------------------------------------------------------------------
# Tab 2: Rules
# --------------------------------------------------------------------------


def _rule_editor(r) -> dict:
    """Typed inputs for a rule's parameters; returns the updated fields."""
    k = f"edit_{r.id}_"
    upd: dict = {}
    if r.type == "exclude_if":
        c1, c2 = st.columns([1, 2])
        ops = [">", ">=", "<", "<=", "==", "!=", "in", "not_in"]
        upd["op"] = c1.selectbox("Operator", ops, index=ops.index(r.op), key=k + "op")
        raw = c2.text_input(f"Value ({r.field})", value=json.dumps(r.value, default=str), key=k + "value", help="JSON: 90, true, \"US\", [\"US\", \"CA\"]")
        try:
            upd["value"] = json.loads(raw)
        except json.JSONDecodeError:
            upd["value"] = raw
    elif r.type == "cross_age":
        c1, c2 = st.columns(2)
        upd["dpd_gt"] = c1.number_input("Days past due >", min_value=0, value=int(r.dpd_gt), key=k + "dpd")
        upd["threshold_pct"] = c2.number_input("Threshold (%)", 0.0, 100.0, float(r.threshold_pct * 100), 1.0, key=k + "thr") / 100
    elif r.type == "concentration_cap":
        upd["max_pct"] = st.number_input("Max % of eligible pool", 0.0, 100.0, float(r.max_pct * 100), 0.5, key=k + "max") / 100
    elif r.type == "advance_rate":
        upd["value"] = st.number_input("Advance rate (%)", 0.0, 100.0, float(r.value * 100), 0.5, key=k + "ar") / 100
    elif r.type == "reserve":
        if r.amount is not None:
            upd["amount"] = st.number_input("Fixed reserve (USD)", 0.0, value=float(r.amount), step=50_000.0, key=k + "amt")
        else:
            upd["pct"] = st.number_input("Reserve (% of net eligible)", 0.0, 100.0, float(r.pct * 100), 0.5, key=k + "pct") / 100
    elif r.type == "facility_limit":
        upd["amount"] = st.number_input("Facility limit (USD)", 0.0, value=float(r.amount), step=500_000.0, key=k + "amt")
    for f, v in upd.items():
        if isinstance(v, float):
            upd[f] = Decimal(repr(round(v, 6)))
    return upd


with tab_rules:
    if S.rules is None:
        st.info("No rules yet. Extract them with the LLM or upload a rules.json (sidebar).")
    else:
        if S.get("dropped"):
            with st.expander(f"{len(S.dropped)} extracted rule(s) failed validation and were dropped"):
                st.json(S.dropped)
        unverified = [i for i, v in S.checks.items() if not v.ok]
        c1, c2, c3 = st.columns(3)
        c1.metric("Rules", len(S.rules.rules))
        c2.metric("Citations verified", f"{len(S.rules.rules) - len(unverified)}/{len(S.rules.rules)}")
        c3.metric("Analyst edits", len(S.edited))

        table = rules_table(S.rules, S.checks, S.included, S.edited)
        styled = table.style.map(
            lambda s: f"color: {CRITICAL}; font-weight: 600" if str(s).startswith("UNVERIFIED") else f"color: #0a8a1f",
            subset=["status"],
        )
        ed = st.data_editor(
            styled,
            key="use_editor",
            hide_index=True,
            width="stretch",
            disabled=[c for c in table.columns if c != "use"],
            column_config={
                "use": st.column_config.CheckboxColumn("Use", help="Unverified rules are excluded by default"),
                "status": st.column_config.TextColumn("Citation"),
                "parameters": st.column_config.TextColumn("Parameters", width="large"),
                "match": st.column_config.NumberColumn("Match", format="%.0f"),
                "quote": st.column_config.TextColumn("Quote", width="large"),
            },
        )
        new_inc = dict(zip(ed["id"], ed["use"]))
        if new_inc != S.included:
            S.included = new_inc
            st.rerun()
        forced = [i for i in unverified if S.included.get(i)]
        if forced:
            st.warning(f"Unverified rule(s) included by analyst override: {', '.join(forced)}")

        st.divider()
        ids = [r.id for r in S.rules.rules]
        default = unverified[0] if unverified else ids[0]
        rid = st.selectbox("Inspect rule", ids, index=ids.index(S.get("inspect", default)) if S.get("inspect", default) in ids else 0)
        S.inspect = rid
        rule = next(r for r in S.rules.rules if r.id == rid)
        orig = next((r for r in S.rules_orig.rules if r.id == rid), rule)
        v = S.checks[rid]

        left, right = st.columns([2, 3], gap="large")
        with left:
            st.markdown(f"**{rid}** · `{rule.type}` · {rule.source.section}")
            if rule.description:
                st.caption(rule.description)
            (st.success if v.ok else st.error)(
                f"{v.status}: match {v.score:.0f}/100 on page {v.matched_page or '-'}" + (f" ({v.reason})" if v.reason else ""),
            )
            upd = _rule_editor(rule)
            try:
                new_rule = type(rule).model_validate({**rule.model_dump(), **upd})
            except ValidationError as e:
                st.error("; ".join(err["msg"] for err in e.errors()))
                new_rule = rule
            if new_rule != rule:
                S.rules = RuleSet(deal_name=S.rules.deal_name, rules=[new_rule if r.id == rid else r for r in S.rules.rules])
                if new_rule == orig:
                    S.edited.discard(rid)
                else:
                    S.edited.add(rid)
                st.rerun()
            if rid in S.edited:
                st.caption(f"Extracted value: {orig.model_dump(exclude={'id', 'description', 'source', 'type'}, mode='json')}")
                if st.button("Revert to extracted value"):
                    S.rules = RuleSet(deal_name=S.rules.deal_name, rules=[orig if r.id == rid else r for r in S.rules.rules])
                    S.edited.discard(rid)
                    for k in [k for k in S.keys() if k.startswith(f"edit_{rid}_")]:
                        del S[k]
                    st.rerun()
        with right:
            n = len(S.pages)
            page = st.number_input("Page", 1, n, v.matched_page or min(rule.source.page, n), key=f"page_{rid}")
            shown = v if page == v.matched_page else match_quote(rule.source.quote, S.pages, page, window=0)
            body = highlight(S.pages[page - 1], shown if shown.score >= 60 else Verification("", "", 0.0, page, None))
            st.markdown(f'<div class="pdfpage">{body}</div>', unsafe_allow_html=True)
            st.caption(f"Cited page {rule.source.page} · quote: “{rule.source.quote}”")


# --------------------------------------------------------------------------
# Tab 3: Certificate
# --------------------------------------------------------------------------


def waterfall_chart(c) -> alt.Chart:
    df = waterfall_steps(c)
    df["display"] = df["label"]
    df["show_label"] = df["kind"] != "Deduction"
    x = alt.X("step:N", sort=alt.SortField("order"), title=None, axis=alt.Axis(labelAngle=-30, labelLimit=180, labelOverlap=False, labelFontSize=11))
    tooltip = [alt.Tooltip("step:N", title="Step"), alt.Tooltip("display:N", title="Amount"), alt.Tooltip("kind:N", title="Type")]
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadius=3, size=26)
        .encode(
            x=x,
            y=alt.Y("start:Q", title="USD", axis=alt.Axis(format="$~s", grid=True, gridOpacity=0.25)),
            y2="end:Q",
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=["Subtotal", "Deduction", "Shortfall"], range=[BLUE, RED, CRITICAL]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=tooltip,
        )
    )
    labels = (
        alt.Chart(df[df.show_label])
        .mark_text(dy=-8, fontSize=11)
        .encode(x=x, y=alt.Y("end:Q"), text=alt.Text("end:Q", format="$,.3~s"))
    )
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(opacity=0.5).encode(y="y:Q")
    return (bars + labels + zero).properties(height=400)


with tab_cert:
    if engine_err:
        st.error(f"Cannot compute: {engine_err}")
    elif cert is None:
        st.info("Load rules to compute the certificate.")
    else:
        if cert.deficiency:
            st.error(
                f"**BORROWING BASE DEFICIENCY.** Outstanding loans {fmt_money(cert.outstanding_loans)} exceed the available "
                f"borrowing base {fmt_money(cert.available_borrowing_base)} by **{fmt_money(cert.deficiency_amount)}**.",
                icon=":material/error:",
            )
        m = st.columns(5)
        m[0].metric("Gross pool", fmt_money(cert.gross_pool), f"{cert.receivable_count:,} receivables", delta_color="off", delta_arrow="off", border=True)
        m[1].metric("Eligible pool", fmt_money(cert.eligible_pool), f"-{fmt_money(cert.total_ineligible)} ineligible", delta_color="off", delta_arrow="off", border=True)
        m[2].metric("Net eligible", fmt_money(cert.net_eligible_pool), f"-{fmt_money(cert.total_concentration_excess)} concentration", delta_color="off", delta_arrow="off", border=True)
        m[3].metric("Borrowing base", fmt_money(cert.borrowing_base), f"{fmt_pct(cert.advance_rate)} advance rate", delta_color="off", delta_arrow="off", border=True)
        m[4].metric(
            "Availability",
            fmt_money(cert.availability),
            "facility limit binds" if cert.available_borrowing_base < cert.borrowing_base else "borrowing base binds",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )
        st.altair_chart(waterfall_chart(cert), width="stretch")

        notes = []
        if S.edited:
            notes.append(f"Analyst overrides in effect: {', '.join(sorted(S.edited))}.")
        excluded = [r.id for r in S.rules.rules if not S.included.get(r.id)]
        if excluded:
            notes.append(f"Rules excluded from computation: {', '.join(excluded)}.")
        for n_ in notes:
            st.warning(n_, icon=":material/edit_note:")

        st.markdown("#### Certificate line items")
        items = line_items(cert)
        items["page"] = items["page"].map(lambda p: "" if pd.isna(p) else str(int(p)))
        st.dataframe(
            items,
            height=36 * (len(items) + 1) + 4,
            hide_index=True,
            width="stretch",
            column_config={
                "line": st.column_config.TextColumn("Line", width="large"),
                "rule_id": st.column_config.TextColumn("Rule"),
                "section": st.column_config.TextColumn("Section"),
                "amount": st.column_config.NumberColumn("Amount (USD)", format="dollar"),
                "page": st.column_config.TextColumn("Page"),
                "quote": st.column_config.TextColumn("Source quote", width="large"),
            },
        )


# --------------------------------------------------------------------------
# Tab 4: Audit
# --------------------------------------------------------------------------

with tab_audit:
    if result is None:
        st.info("Nothing computed yet.")
    else:
        audit = result.audit.copy()
        names = tape.set_index("receivable_id")["obligor_name"] if "obligor_name" in tape.columns else None
        audit["obligor"] = audit["group"].str.replace("obligor_id=", "", regex=False)
        if names is not None:
            audit["obligor_name"] = audit["receivable_id"].map(names).fillna("")
        audit["amount_excluded"] = audit["amount_excluded"].astype(float)

        f1, f2, f3 = st.columns([2, 2, 1])
        rules_sel = f1.multiselect("Rule", sorted(audit.rule_id.unique()), placeholder="All rules")
        q = f2.text_input("Search receivable / obligor", placeholder="e.g. INV-33 or OBL-0002")
        primary = f3.toggle("Counted only", value=False, help="Hide secondary hits on rows already excluded by an earlier rule")
        view = audit
        if rules_sel:
            view = view[view.rule_id.isin(rules_sel)]
        if q:
            mask = view.receivable_id.str.contains(q, case=False) | view.group.str.contains(q, case=False)
            if "obligor_name" in view:
                mask |= view.obligor_name.str.contains(q, case=False)
            view = view[mask]
        if primary:
            view = view[view.is_primary]

        a1, a2, a3 = st.columns(3)
        a1.metric("Audit rows", f"{len(view):,}")
        a2.metric("Amount excluded", fmt_money(view.amount_excluded.sum()))
        a3.metric("Receivables", f"{view.loc[view.receivable_id != '', 'receivable_id'].nunique():,}")
        cols = ["receivable_id", "obligor", "obligor_name", "rule_id", "rule_type", "amount_excluded", "is_primary", "reason", "page", "section", "quote"]
        st.dataframe(
            view[[c for c in cols if c in view.columns]],
            hide_index=True,
            width="stretch",
            height=520,
            column_config={
                "amount_excluded": st.column_config.NumberColumn("Amount excluded", format="dollar"),
                "is_primary": st.column_config.CheckboxColumn("Counted"),
                "reason": st.column_config.TextColumn("Reason", width="large"),
                "quote": st.column_config.TextColumn("Source quote", width="large"),
            },
        )
        st.caption(
            "A receivable hit by several rules is counted once, under the first rule in engine order; later hits are listed "
            "with amount 0 (Counted = off). Concentration rows are per obligor (partial exclusion), not per receivable."
        )


# --------------------------------------------------------------------------
# Downloads
# --------------------------------------------------------------------------

with st.sidebar:
    if S.rules is not None:
        st.divider()
        st.markdown("**Export**")
        st.download_button("rules.json", dump_rules(S.rules), "rules.json", "application/json", width="stretch")
        if result is not None:
            slug = S.deal_name.lower().replace(" ", "_")
            excluded_ids = [r.id for r in S.rules.rules if not S.included.get(r.id)]
            st.download_button(
                "Certificate (PDF)",
                certificate_pdf(result, active, S.checks, S.rules_orig, excluded_ids),
                f"bbc_{slug}_{S.as_of.isoformat()}.pdf",
                "application/pdf",
                type="primary",
                width="stretch",
            )
            st.download_button(
                "Certificate + audit (XLSX)",
                certificate_xlsx(result, active, S.checks, S.rules_orig),
                f"bbc_{slug}_{S.as_of.isoformat()}.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
            st.download_button(
                "Audit trail (CSV)",
                result.audit.to_csv(index=False, lineterminator="\n"),
                "audit.csv",
                "text/csv",
                width="stretch",
            )
