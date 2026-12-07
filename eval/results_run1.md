# basecheck eval results

- Model: `openai/gpt-oss-120b`  ·  runs per deal: 5  ·  generated 2026-12-06 18:25 UTC
- Runs: 15 total, 2 errored
- Borrowing base is computed end to end: LLM header mapping + citation-verified LLM rules.

## Summary by deal

| Deal | Runs | Rule precision | Rule recall | Citations verified | Exact BB match | Header mapping acc. | Mean latency (s) | Mean cost ($) |
|---|---|---|---|---|---|---|---|---|
| deal_a | 5 | 100.0% | 100.0% | 95.0% | 40.0% | 100.0% | 43.7 | 0.0035 |
| deal_b | 5 | 100.0% | 100.0% | 100.0% | 80.0% | 100.0% | 46.9 | 0.0032 |
| deal_c | 5 | 100.0% | 100.0% | 93.3% | 80.0% | 100.0% | 66.7 | 0.0041 |
| **All** | 15 | 100.0% | 100.0% | 95.7% | 66.7% | 100.0% | 52.4 | 0.0036 |

## Precision / recall by rule type

| Rule type | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| exclude_if | 52 | 0 | 0 | 100.0% | 100.0% |
| cross_age | 13 | 0 | 0 | 100.0% | 100.0% |
| concentration_cap | 13 | 0 | 0 | 100.0% | 100.0% |
| advance_rate | 13 | 0 | 0 | 100.0% | 100.0% |
| reserve | 13 | 0 | 0 | 100.0% | 100.0% |
| facility_limit | 13 | 0 | 0 | 100.0% | 100.0% |

## Failure analysis

| Deal | Kind | Detail | Runs |
|---|---|---|---|
| deal_a | unverified citation | `excl_defaulted: best match 78 < 90` | 1 |
| deal_a | unverified citation | `cross_age_defaulted: best match 89 < 90` | 1 |
| deal_c | unverified citation | `facility_limit: best match 81 < 90` | 2 |
| deal_c | unverified citation | `conc_obligor: best match 80 < 90` | 1 |
| deal_a | run error | `LLMError: extraction failed: no usable model output` | run 2 |
| deal_b | run error | `LLMError: extraction failed: no usable model output` | run 3 |
