"""Eval harness: LLM extraction + header mapping vs. ground truth.

    python eval/run_eval.py                 # live: 3 deals x 5 runs, needs ANTHROPIC_API_KEY
    python eval/run_eval.py --runs 2 --deals deal_c
    python eval/run_eval.py --replay        # harness self-test, no API (feeds ground truth back)

For every (deal, run) it maps the tape headers and extracts rules from the PDF
with the LLM, verifies citations, then computes the borrowing base END TO END
(LLM-mapped tape + verified LLM rules) and compares with ground truth.

Reported:
* per-rule-type precision / recall: a predicted rule matches an expected rule
  of the same type when its parameters are equal; an ``exclude_if`` also
  matches if it excludes exactly the same rows of the deal's tape (e.g.
  ``dpd >= 91`` vs ``dpd > 90``);
* citation verification rate (verified / extracted rules);
* % of runs whose borrowing base AND availability match ground truth to the cent;
* header-mapping accuracy (columns mapped correctly / columns);
* mean latency and cost per run (mapping + extraction calls, incl. retries).

Live results go to eval/results.md; --replay writes eval/results_replay.md.
Raw per-run JSON goes to eval/runs/ (gitignored).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from basecheck.engine import compute, exclude_mask, prepare_tape, summary  # noqa: E402
from basecheck.extract import extract_rules, load_rules, rule_to_wire  # noqa: E402
from basecheck.ingest import load_raw, map_headers, normalize  # noqa: E402
from basecheck.llm import LLMResponse, Usage, get_llm  # noqa: E402
from basecheck.schema import RULE_TYPES, RuleSet  # noqa: E402
from basecheck.verify import verified_only, verify_rules  # noqa: E402

DEALS_DIR = ROOT / "data_gen" / "deals"
EVAL_DIR = ROOT / "eval"


# --------------------------------------------------------------------------
# Rule matching
# --------------------------------------------------------------------------


def _dec(x):
    return None if x is None else Decimal(str(x))


def _norm_value(v):
    if isinstance(v, list):
        return tuple(sorted(str(x).upper() for x in v))
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float, Decimal)):
        return _dec(v)
    return str(v).upper()


def rules_equivalent(p, e, tape: pd.DataFrame) -> bool:
    if p.type != e.type:
        return False
    t = p.type
    if t == "exclude_if":
        if p.field == e.field and p.op == e.op and _norm_value(p.value) == _norm_value(e.value):
            return True
        try:  # behavioural equivalence on this deal's tape
            return p.field == e.field and exclude_mask(tape, p).equals(exclude_mask(tape, e))
        except Exception:
            return False
    if t == "cross_age":
        return (p.group_by, p.dpd_gt, _dec(p.threshold_pct)) == (e.group_by, e.dpd_gt, _dec(e.threshold_pct))
    if t == "concentration_cap":
        return (p.group_by, _dec(p.max_pct)) == (e.group_by, _dec(e.max_pct))
    if t == "advance_rate":
        return _dec(p.value) == _dec(e.value)
    if t == "reserve":
        return (_dec(p.amount), _dec(p.pct)) == (_dec(e.amount), _dec(e.pct))
    if t == "facility_limit":
        return _dec(p.amount) == _dec(e.amount)
    return False


def match_rules(pred: RuleSet, exp: RuleSet, tape: pd.DataFrame):
    """Greedy one-to-one matching. Returns (tp, fp, fn) as lists of rules."""
    unmatched = list(exp.rules)
    tp, fp = [], []
    for p in pred.rules:
        hit = next((e for e in unmatched if rules_equivalent(p, e, tape)), None)
        if hit is not None:
            unmatched.remove(hit)
            tp.append(p)
        else:
            fp.append(p)
    return tp, fp, unmatched


# --------------------------------------------------------------------------
# Replay LLM (harness self-test without an API)
# --------------------------------------------------------------------------


class ReplayLLM:
    """Answers mapping and extraction prompts with the deal's ground truth."""

    model = "replay"

    def __init__(self, gt: dict, rules: RuleSet):
        self.gt, self.rules = gt, rules

    def complete_json(self, system, user, schema, max_tokens=16000) -> LLMResponse:
        if "mappings" in schema["properties"]:
            data = {"mappings": [{"source": s, "target": t, "confidence": 1.0} for s, t in self.gt["header_mapping"].items()]}
        else:
            data = {"rules": [rule_to_wire(r) for r in self.rules.rules]}
        return LLMResponse(data=data, text=json.dumps(data), model=self.model, latency_s=0.0)


# --------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------


def load_deal(deal: str) -> dict:
    d = DEALS_DIR / deal
    gt = json.loads((d / "ground_truth.json").read_text(encoding="utf-8"))
    return {
        "deal": deal,
        "gt": gt,
        "expected": load_rules(d / "rules.json"),
        "raw": load_raw(d / gt["tape_file"]),
        "pdf": (d / "agreement.pdf").read_bytes(),
        "as_of": date.fromisoformat(gt["as_of_date"]),
        "canon": prepare_tape(pd.read_csv(d / "tape_canonical.csv"), date.fromisoformat(gt["as_of_date"])),
    }


def run_once(ctx: dict, llm, run: int) -> dict:
    gt = ctx["gt"]
    out: dict = {"deal": ctx["deal"], "run": run, "error": None}
    usage = Usage()
    t0 = time.perf_counter()
    try:
        mapping = map_headers(ctx["raw"], llm, usage)
        got = {m.source: m.target for m in mapping}
        out["mapping_correct"] = sum(got.get(s) == t for s, t in gt["header_mapping"].items())
        out["mapping_total"] = len(gt["header_mapping"])
        out["mapping_errors"] = {s: got.get(s) for s, t in gt["header_mapping"].items() if got.get(s) != t}

        ext = extract_rules(ctx["pdf"], llm, deal_name=gt["deal_name"])
        usage.calls += ext.usage.calls
        usage.input_tokens += ext.usage.input_tokens
        usage.output_tokens += ext.usage.output_tokens
        usage.latency_s += ext.usage.latency_s
        usage.cost_usd += ext.usage.cost_usd
        pred = ext.ruleset
        out["rules"] = json.loads(pred.model_dump_json())["rules"]
        out["dropped"] = ext.dropped
        out["attempts"] = ext.attempts

        checks = verify_rules(pred, ctx["pdf"])
        out["n_rules"] = len(pred.rules)
        out["n_verified"] = sum(v.ok for v in checks.values())
        out["unverified"] = {k: v.reason for k, v in checks.items() if not v.ok}

        tp, fp, fn = match_rules(pred, ctx["expected"], ctx["canon"])
        out["tp"] = [r.type for r in tp]
        out["fp"] = [{"type": r.type, "id": r.id, "rule": json.loads(r.model_dump_json())} for r in fp]
        out["fn"] = [{"type": r.type, "id": r.id} for r in fn]

        tape, _ = normalize(ctx["raw"], mapping, ctx["as_of"])
        cert = compute(tape, verified_only(pred, checks), ctx["as_of"], Decimal(gt["outstanding_loans"])).certificate
        s = summary(cert)
        out["borrowing_base"] = s["borrowing_base"]
        out["availability"] = s["availability"]
        out["bb_match"] = s["borrowing_base"] == gt["expected"]["borrowing_base"] and s["availability"] == gt["expected"]["availability"]
    except Exception as e:  # a failed run counts as a miss, never crashes the eval
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc(limit=3)
        out["bb_match"] = False
    out["wall_s"] = round(time.perf_counter() - t0, 2)
    out["llm_latency_s"] = round(usage.latency_s, 2)
    out["cost_usd"] = round(usage.cost_usd, 5)
    out["input_tokens"], out["output_tokens"], out["llm_calls"] = usage.input_tokens, usage.output_tokens, usage.calls
    return out


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def pct(a, b) -> str:
    return "n/a" if not b else f"{100 * a / b:.1f}%"


def report(results: list[dict], model: str, runs: int, replay: bool) -> str:
    ok = [r for r in results if not r["error"]]
    lines = [
        f"# basecheck eval results{' (REPLAY self-test - not model results)' if replay else ''}",
        "",
        f"- Model: `{model}`  ·  runs per deal: {runs}  ·  generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Runs: {len(results)} total, {len(results) - len(ok)} errored",
        "- Borrowing base is computed end to end: LLM header mapping + citation-verified LLM rules.",
        "",
        "## Summary by deal",
        "",
        "| Deal | Runs | Rule precision | Rule recall | Citations verified | Exact BB match | Header mapping acc. | Mean latency (s) | Mean cost ($) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    by_deal = defaultdict(list)
    for r in results:
        by_deal[r["deal"]].append(r)

    def row(name, rs):
        okr = [r for r in rs if not r["error"]]
        tp = sum(len(r["tp"]) for r in okr)
        fp = sum(len(r["fp"]) for r in okr)
        fn = sum(len(r["fn"]) for r in okr)
        ver = sum(r["n_verified"] for r in okr)
        nrul = sum(r["n_rules"] for r in okr)
        mc = sum(r["mapping_correct"] for r in okr)
        mt = sum(r["mapping_total"] for r in okr)
        bb = sum(r["bb_match"] for r in rs)
        lat = sum(r["llm_latency_s"] for r in rs) / len(rs)
        cost = sum(r["cost_usd"] for r in rs) / len(rs)
        return f"| {name} | {len(rs)} | {pct(tp, tp + fp)} | {pct(tp, tp + fn)} | {pct(ver, nrul)} | {pct(bb, len(rs))} | {pct(mc, mt)} | {lat:.1f} | {cost:.4f} |"

    for deal in sorted(by_deal):
        lines.append(row(deal, by_deal[deal]))
    lines.append(row("**All**", results))

    lines += ["", "## Precision / recall by rule type", "", "| Rule type | TP | FP | FN | Precision | Recall |", "|---|---|---|---|---|---|"]
    for t in RULE_TYPES:
        tp = sum(r["tp"].count(t) for r in ok)
        fp = sum(sum(x["type"] == t for x in r["fp"]) for r in ok)
        fn = sum(sum(x["type"] == t for x in r["fn"]) for r in ok)
        lines.append(f"| {t} | {tp} | {fp} | {fn} | {pct(tp, tp + fp)} | {pct(tp, tp + fn)} |")

    # Failure analysis -----------------------------------------------------
    misses = defaultdict(int)
    for r in ok:
        for x in r["fn"]:
            misses[(r["deal"], "missed", x["id"])] += 1
        for x in r["fp"]:
            rule = {k: v for k, v in x["rule"].items() if k not in ("source", "description", "id")}
            misses[(r["deal"], "spurious/wrong", json.dumps(rule, sort_keys=True))] += 1
        for k, why in r["unverified"].items():
            misses[(r["deal"], "unverified citation", f"{k}: {why}")] += 1
        for s, got in r["mapping_errors"].items():
            misses[(r["deal"], "header mis-mapped", f"{s} -> {got}")] += 1
    errs = [r for r in results if r["error"]]
    lines += ["", "## Failure analysis", ""]
    if not misses and not errs:
        lines.append("No misses.")
    else:
        lines += ["| Deal | Kind | Detail | Runs |", "|---|---|---|---|"]
        for (deal, kind, detail), n in sorted(misses.items(), key=lambda kv: (kv[0][0], -kv[1])):
            lines.append(f"| {deal} | {kind} | `{detail}` | {n} |")
        for r in errs:
            lines.append(f"| {r['deal']} | run error | `{r['error'][:160]}` | run {r['run']} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--deals", nargs="+", default=["deal_a", "deal_b", "deal_c"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--replay", action="store_true", help="self-test the harness with ground-truth answers (no API)")
    args = ap.parse_args()

    ctxs = {d: load_deal(d) for d in args.deals}
    if args.replay:
        llms = {d: ReplayLLM(c["gt"], c["expected"]) for d, c in ctxs.items()}
        model = "replay"
    else:
        llm = get_llm()
        if llm is None:
            sys.exit("ANTHROPIC_API_KEY is not set (use --replay to self-test the harness without an API).")
        llms = {d: llm for d in ctxs}
        model = llm.model

    jobs = [(d, i) for d in args.deals for i in range(1, args.runs + 1)]
    print(f"Running {len(jobs)} job(s) with {model} ...", flush=True)
    def job(j):
        r = run_once(ctxs[j[0]], llms[j[0]], j[1])
        status = "ERROR " + r["error"] if r["error"] else f"BB {'match' if r['bb_match'] else 'MISMATCH'}"
        extra = f"  unverified={list(r['unverified'])}" if r.get("unverified") else ""
        print(f"  {r['deal']} run {r['run']}: {status}  ({r['wall_s']}s, ${r['cost_usd']:.4f}){extra}", flush=True)
        return r

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(job, jobs))

    md = report(results, model, args.runs, args.replay)
    out = EVAL_DIR / ("results_replay.md" if args.replay else "results.md")
    out.write_text(md, encoding="utf-8")
    runs_dir = EVAL_DIR / "runs"
    runs_dir.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_model = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in model)
    (runs_dir / f"{stamp}_{safe_model}.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print()
    print(md)
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
