# basecheck

**Auditable borrowing-base certificates for private credit.** Upload a receivables tape and a credit agreement; basecheck produces a borrowing-base certificate in which every number traces to the exact clause of the agreement (page + verbatim quote) and to the exact tape rows it excluded. An LLM reads the agreement and the messy spreadsheet headers. A deterministic engine does all the arithmetic. Every citation is checked against the PDF before a rule is allowed to move a dollar.

[![tests](https://github.com/ard714/basecheck/actions/workflows/tests.yml/badge.svg)](https://github.com/ard714/basecheck/actions/workflows/tests.yml) ![python](https://img.shields.io/badge/python-3.11-blue)

![Certificate for the Cobalt demo deal: KPI tiles, a borrowing-base deficiency banner, and a waterfall from gross pool to availability](docs/certificate.png)

<details>
<summary>Rules tab: every extracted rule with its verified citation, and the matched quote highlighted on the PDF page</summary>

![Rules tab with nine verified rules and the cited clause highlighted on page 1 of the agreement](docs/rules.png)

</details>

## Architecture

```mermaid
flowchart LR
    T[Tape CSV / XLSX] --> L[load_raw<br/>find header row,<br/>drop title/blank rows]
    L --> M{{LLM: map headers<br/>to canonical schema}}
    M --> N[normalize<br/>deterministic parsing:<br/>$, dates, flags, countries]
    P[Credit agreement PDF] --> X[pdfplumber<br/>page text]
    X --> E{{LLM: extract rules<br/>typed JSON DSL + citations}}
    E --> V[verify<br/>quote on cited page?<br/>numbers match?]
    X --> V
    V -->|VERIFIED rules only| G[engine<br/>pandas + Decimal]
    N --> G
    G --> C[Certificate<br/>+ audit trail]
    C --> UI[Streamlit UI]
    C --> R[PDF / XLSX export]
    A((Analyst)) -. edits mapping,<br/>edits / toggles rules .-> UI

    classDef llm fill:#fff4d6,stroke:#c99a00;
    class M,E llm;
```

The two yellow boxes are the only places an LLM runs. Both return JSON that a pydantic model validates before anything uses it. If validation fails, the errors go back to the model for one retry. Rules that are still invalid after that are dropped and reported, never repaired by guesswork.

| Module | What it does |
|---|---|
| [`schema.py`](basecheck/schema.py) | Canonical tape schema and the rule DSL: a pydantic discriminated union of `exclude_if`, `cross_age`, `concentration_cap`, `advance_rate`, `reserve` and `facility_limit`. Each rule carries `source: {page, section, quote}`. Percentages must be fractions ≤ 1, so a "10" where "0.10" was meant fails validation instead of becoming a 1000% cap. |
| [`ingest.py`](basecheck/ingest.py) | Finds the header row under title rows. Maps headers with the LLM, or with a deterministic fuzzy matcher when no key is set. Parses `$1,234.56`, `(1,000)`, ISO / US / `04-Mar-2026` / Excel-serial dates, and Y/N/TRUE/1 flags. Values it can't parse are reported, never guessed. |
| [`extract.py`](basecheck/extract.py) | Sends the PDF text to the model with `=== PAGE n ===` markers and gets rules back as structured JSON (flat, one shape for every rule type). The prompt covers defined terms, amendments that override earlier text, and skipping criteria the tape can't express. |
| [`verify.py`](basecheck/verify.py) | Citation check; see [Verification](#citation-verification). |
| [`engine.py`](basecheck/engine.py) | The deterministic computation and the row-level audit trail. |
| [`report.py`](basecheck/report.py) | Certificate PDF (byte-identical across runs) and XLSX with Certificate, Rules and Audit sheets. |
| [`llm.py`](basecheck/llm.py) | `complete_json(system, user, schema)`: the only LLM interface. There are two providers, each using strict JSON-schema structured outputs: **Claude** (official `anthropic` SDK) and **open-weight models on Groq** (`openai/gpt-oss-120b` by default, called over plain HTTPS with no extra dependency). Adding another provider means implementing one method. |
| [`app.py`](app.py) | Streamlit UI with Mapping, Rules, Certificate and Audit tabs. |

## Why the LLM never does math

A borrowing-base certificate is a legal representation to a lender, and a wrong number can trigger a default. LLMs are good at reading legal language and poor at summing 2,000 balances. So the work is split:

* **The LLM transcribes:** "ten percent (10%)" becomes `max_pct: 0.10`, with the page and the verbatim quote it came from. It also proposes which spreadsheet column is the balance. Neither output is a calculation, and both can be checked: the quote against the PDF, the mapping by a person.
* **The engine computes:** plain pandas and `Decimal`. The same tape plus the same `rules.json` gives **byte-identical** output, which the tests check, including with the tape rows shuffled. The certificate records SHA-256 hashes of both inputs, so any certificate can be reproduced later.
* **The LLM never writes code:** it emits instances of six fixed rule types. Nothing it produces is ever executed.

That makes every output either deterministic or checkable, and every number in the certificate has a reason someone can audit.

## Engine order of operations

1. **Gross pool** = sum of `balance` over every row.
2. **Ineligibles:** all `exclude_if` rules (in rule order), then all `cross_age` rules. A row hit by several rules is counted **once**, under the first rule that hit it. Every hit is still listed in the audit trail; secondary hits show `amount_excluded = 0`.
3. **Eligible pool** = gross − ineligibles.
4. **Concentration excess:** for each `concentration_cap`, each group's eligible balance above `max_pct × eligible pool` is excess. This is a partial exclusion: only the excess is removed, not the whole obligor.
5. **Borrowing base** = `advance_rate × (eligible − concentration excess) − reserves`, floored at 0.
6. **Availability** = `min(BB, facility_limit) − outstanding loans`. A **BB deficiency** is flagged when outstanding > min(BB, limit).

**Assumptions** (each one is a choice a real agreement could make differently):

* Concentration is a **single pass** against the step-3 eligible pool. It does not iterate to a fixed point, even though removing excess shrinks the pool and could push other obligors over the cap. Excess from several cap rules is summed.
* The cross-age share is measured on the obligor's **gross** balance, including rows already excluded by other rules.
* Percentage reserves apply to the **net** eligible pool (eligible − concentration excess).
* Money is `Decimal`. Balances are rounded to cents on load and every line item is rounded half-up to cents.
* If the tape has no days-past-due column, it is derived as `max(0, as_of − due_date)`.
* Dates written with slashes are read as US `M/D/Y`.
* Citations that fail verification remove the rule from the calculation by default. An analyst can force a rule back in; the UI warns when that happens.

## Citation verification

For each rule, `source.quote` is matched against the text of the cited page, ignoring case and whitespace, using rapidfuzz `partial_ratio`. If it isn't found there, the pages either side are searched. A rule is **VERIFIED** only if:

1. the best match scores ≥ 90, **and**
2. every number in the quote also appears in the matched span of the PDF text.

Check 2 is there because fuzzy matching alone misses a quote with a changed number. `The "Advance Rate" shall be ninety-five percent (95%)` scores **92.5** against the real `eighty-five percent (85%)` clause. That's above the threshold, but `95` isn't in the source, so the rule is rejected ([test](tests/test_extract_verify.py)).

What verification can't catch is a **real quote attached to the wrong term**, such as the pre-amendment cap in Deal C. The eval scores those cases separately, since rules are compared to ground truth rather than to the PDF.

## Synthetic deals

`python -m data_gen.generate` regenerates everything, seeded and byte-identical, into [`data_gen/deals/`](data_gen/deals). There are three deals, each with about 2,000 receivables across 150 obligors:

| Deal | Tape quirks | Agreement traps | Result |
|---|---|---|---|
| A: Meridian | CSV with a title row, `$1,234.56` amounts, US dates, Y/N flags, blank rows at the end | "ninety (90)" defined in Art. I, used in §5.01; a per-invoice cap of $250k | One obligor at ~14% of the pool → concentration excess |
| B: Harbor Point | XLSX with two title rows, `balance_usd`-style headers, mixed date formats, **no DPD column** | "Approved Country" defined far from where it's used; the reserve is a **%** | The $12M facility limit binds |
| C: Cobalt | CSV with `Amt`, three date formats, TRUE/FALSE/1/0 flags | **Amendment No. 1 changes the 12.5% concentration cap to 8%** | **BB deficiency** of $667,931.07 |

Every deal also includes:
* cross-aged obligors;
* affiliate, government and foreign obligors;
* receivables more than 90 days past due;
* eligibility criteria the DSL can't express, which extraction must skip.

`ground_truth.json` holds, per deal:
* the expected rules, header mapping and headline numbers;
* the numbers are computed by the engine from hand-written rules, whose quotes the generator checks against its own PDF.

`rules.json` serves as the saved extraction for cached mode.

## Eval results

`eval/run_eval.py` runs each of the 3 deals N=5 times. Each run does LLM header mapping, LLM extraction, citation verification, and then computes the borrowing base **end to end** (LLM-mapped tape + verified LLM rules). Reported:

* per-rule-type precision and recall;
* the citation verification rate;
* the % of runs whose borrowing base *and* availability match to the cent;
* header-mapping accuracy;
* mean latency and cost per run.

A predicted `exclude_if` counts as correct if it excludes exactly the same rows as the expected rule, so `dpd >= 91` matches `dpd > 90`.

### Live results: `openai/gpt-oss-120b` on Groq, 3 deals × 5 runs

From [`eval/results_run2.md`](eval/results_run2.md):

| Deal | Rule precision | Rule recall | Citations verified | Exact BB match | Header mapping | Mean cost |
|---|---|---|---|---|---|---|
| deal_a | 100% | 100% | 100% | 5/5 | 100% | $0.0040 |
| deal_b | 100% | 100% | 97.5% | 4/5 | 100% | $0.0038 |
| deal_c | 100% | 100% | 94.4% | 1/2 completed | 100% | $0.0022 |

What the failures were:

* **3 runs errored** (deal_c, runs 3–5) on Groq's free-tier limit of 8,000 tokens per minute, before the model answered. The client now waits out per-minute limits, and stops immediately on a daily-quota error.
* **2 borrowing-base mismatches came from citations, not math.** The model shortened a clause with an ellipsis (`"aggregate principal amount ... not to exceed thirty million Dollars"`). Each piece was verbatim, but the joined string isn't in the PDF, so the verifier rejected the rule and the engine left it out, exactly as designed. The verifier now accepts elided quotes when every piece (≥ 8 characters) matches in order on the same page and its numbers match. Re-scoring the same saved outputs gives 12/12 exact matches. A fresh run with the new verifier is still to do.
* The model **picked up the Deal C amendment** (concentration cap 12.5% → 8%) in every completed run.

The earlier run 1 is in [`eval/results_run1.md`](eval/results_run1.md).

The harness itself is tested ([`tests/test_eval.py`](tests/test_eval.py)):
* a perfect answer scores 100%;
* the **amendment trap** (cap 12.5% with a genuine, verifiable quote) scores as an FP + FN with a BB mismatch;
* a fabricated reserve quote is unverified, so the rule is excluded and the BB mismatches;
* an equivalent exclusion scores as a match.

`python eval/run_eval.py --replay` runs the whole pipeline with ground truth as the "model" answer, as a no-API smoke test.

## How to run

```bash
# uv
uv venv --python 3.11 && uv pip install -e ".[dev]"
# or pip
python3.11 -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"

pytest                       # 134 tests, no API key needed
streamlit run app.py         # demo deals work in cached mode without a key

cp .env.example .env         # set ANTHROPIC_API_KEY or GROQ_API_KEY (optionally LLM_MODEL / LLM_EFFORT)
set -a; . ./.env; set +a     # export it into the shell
python -m basecheck.extract data_gen/deals/deal_c/agreement.pdf -o /tmp/rules.json
python eval/run_eval.py      # 3 deals x 5 runs
```

| Env var | Default | |
|---|---|---|
| `ANTHROPIC_API_KEY` | (none) | Use Claude. |
| `GROQ_API_KEY` | (none) | Use open-weight models on Groq. With **no key at all** the app runs in **cached mode**: demo deals use their pre-extracted `rules.json`, headers are fuzzy-matched, and you can upload a `rules.json`. |
| `LLM_PROVIDER` | the provider whose key is set (Anthropic first) | `anthropic` or `groq` |
| `LLM_MODEL` | `claude-opus-5-5` / `openai/gpt-oss-120b` | Any model id for the chosen provider |
| `LLM_EFFORT` | `medium` | `low` … `max` (gpt-oss takes up to `high`) |

Settings are read from the environment only (no dotenv dependency); `.env` is gitignored. For hosting, `requirements.txt` installs the package. [`render.yaml`](render.yaml) deploys the app to Render as a free web service in cached mode (New → Blueprint → pick this repo); add `GROQ_API_KEY` in the Render dashboard to enable live extraction.

## Tests

134 tests, about 25 s, no network:

* every DSL rule type and comparison operator on small hand-built tables;
* cross-age × concentration interaction, and a row hit by two rules counted once;
* the audit trail adds up to the certificate totals;
* determinism, including shuffled tape rows;
* DSL validation;
* the ground truth reproduces from the files on disk, and every ground-truth quote is on its page;
* header mapping on the 3 messy tapes with the LLM mocked, including retry on invalid output;
* parsers;
* extraction retry, and dropping invalid rules;
* `verify.py` rejecting fabricated and number-tampered quotes;
* the Anthropic and Groq request shapes, Groq retry/backoff, and provider selection, checked against fake clients;
* waterfall reconciliation;
* PDF/XLSX export (the PDF is byte-identical);
* the eval harness scoring mistakes;
* headless Streamlit UI tests, including editing a cap and checking it recomputes.

## Limitations and next steps

* **PDF highlighting uses extracted text, not page coordinates.** Next: store character bounding boxes from pdfplumber and draw the highlight on the rendered page image.
* **Only text-based PDFs.** Scanned agreements need OCR first, and tables inside agreements (advance-rate grids by bucket) need table extraction.
* **Multi-period tape reconciliation:** roll-forward from the last certificate (collections, new originations, dilution) to catch tapes that don't tie out.
* **Covenant tests:** the same DSL plus engine pattern for financial covenants (leverage, interest coverage, default and dilution ratios) with their cure periods.
* **Slack Q&A:** "why did availability drop $400k vs last month?", answered from the audit-trail diff, with citations.
* **DSL coverage:** per-bucket advance rates, tiered concentration limits (top-5 obligors), excess-concentration ordering, and rules defined against fields the tape doesn't carry. Anything the DSL can't express is currently skipped, and a person has to notice.
* **Verification is lexical:** it proves a quote exists, not that the quote supports the extracted number. A real quote attached to the wrong term (the amendment trap) needs a semantic check. Next would be a second, independent extraction pass that must agree.
* **Evaluation is small and synthetic:** 3 deals written by the same author as the prompt. Real agreements are 100+ pages with cross-references across many sections.
