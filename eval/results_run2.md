# basecheck eval results

- Model: `openai/gpt-oss-120b`  ·  runs per deal: 5  ·  generated 2026-12-06 19:06 UTC
- Runs: 15 total, 3 errored
- Borrowing base is computed end to end: LLM header mapping + citation-verified LLM rules.

## Summary by deal

| Deal | Runs | Rule precision | Rule recall | Citations verified | Exact BB match | Header mapping acc. | Mean latency (s) | Mean cost ($) |
|---|---|---|---|---|---|---|---|---|
| deal_a | 5 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 42.8 | 0.0040 |
| deal_b | 5 | 100.0% | 100.0% | 97.5% | 80.0% | 100.0% | 48.1 | 0.0038 |
| deal_c | 5 | 100.0% | 100.0% | 94.4% | 40.0% | 100.0% | 34.5 | 0.0022 |
| **All** | 15 | 100.0% | 100.0% | 98.1% | 73.3% | 100.0% | 41.8 | 0.0033 |

## Precision / recall by rule type

| Rule type | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| exclude_if | 48 | 0 | 0 | 100.0% | 100.0% |
| cross_age | 12 | 0 | 0 | 100.0% | 100.0% |
| concentration_cap | 12 | 0 | 0 | 100.0% | 100.0% |
| advance_rate | 12 | 0 | 0 | 100.0% | 100.0% |
| reserve | 12 | 0 | 0 | 100.0% | 100.0% |
| facility_limit | 12 | 0 | 0 | 100.0% | 100.0% |

## Failure analysis

| Deal | Kind | Detail | Runs |
|---|---|---|---|
| deal_b | unverified citation | `conc_obligor: best match 83 < 90` | 1 |
| deal_c | unverified citation | `facility_limit: best match 81 < 90` | 1 |
| deal_c | run error | `LLMError: extraction failed: no usable model output (last error: Groq HTTP 429: Rate limit reached for model `openai/gpt-oss-120b` in organization `org_…` | run 3 |
| deal_c | run error | `LLMError: extraction failed: no usable model output (last error: Groq HTTP 429: Rate limit reached for model `openai/gpt-oss-120b` in organization `org_…` | run 4 |
| deal_c | run error | `LLMError: extraction failed: no usable model output (last error: Groq HTTP 429: Rate limit reached for model `openai/gpt-oss-120b` in organization `org_…` | run 5 |
