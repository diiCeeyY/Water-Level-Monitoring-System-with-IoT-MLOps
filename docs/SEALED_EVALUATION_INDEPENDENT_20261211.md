# Independent sealed-holdout evaluation

Frozen 2026-12-10 before generating independent holdout data.

## Purpose and limits

This is one additional synthetic draw to measure how the frozen candidate
performs on another generated history. It is not a replacement for, retry of,
or correction to the 2026-12-10 evaluation. The original evaluation and its
**FAIL** remain unchanged and must be reported alongside this result. A pass
here does not erase the previous failure.

## Frozen evaluation

- Seed: `20261211`. Do not retry this seed or choose another seed based on
  results.
- Use the existing `params.yaml`, tank configuration, and generator. Generate
  90 days with split durations `[63, 12, 15]`; the test interval is generated
  days 76–90. Retain only telemetry from the 8-day serving context before the
  test interval through the end of day 90. Retain event labels overlapping
  the test interval only.
- Destination: `data/sealed/independent-20261211/`, containing
  `historical_90d.parquet` and `events_90d.parquet`. Preserve all existing
  sealed data.
- DVC-track the expanded `data/sealed/` directory before scoring.
- Evaluate only the unchanged registered champion candidates:

  | Model | Version | MLflow run |
  |---|---:|---|
  | `wlm-forecast-6h` | 2 | `d6b1f595469c4faaabcd920732e55b54` |
  | `wlm-forecast-24h` | 2 | `d3c227ba8314471b84533739891e0a59` |
  | `wlm-anomaly-iforest` | 1 | `f9f212d4674d4a9abe7e9134a7754c04` |

- Use one dedicated run in the `wlm-sealed-evaluation` MLflow experiment,
  tagged with evaluation type `sealed_holdout_independent`, seed `20261211`,
  the candidate run IDs above, and this policy path. Record its ID here before
  generation.
- Use the unchanged acceptance criteria and reporting rules in
  [SEALED_EVALUATION.md](./SEALED_EVALUATION.md), including the MAE-naive
  comparison, low-level MAE, regime-aware bias limits, six-hour warning rule,
  and false-alarm reporting. Do not tune candidates or gates after scoring.
- Score exactly once. The scorer must refuse an existing report or a repeated
  evaluation run. If there are no critical crossings, early warning is **NOT
  VERIFIED**.

The scorer and its CLI were preflighted on `data/raw` before any independent
data was generated. The preflight result was not saved or logged.

## Exact run record

- Dedicated MLflow evaluation run ID: `11554bb3e47a431d832551eafed39abe`.
- Generator command:

  ```powershell
  .venv\Scripts\python.exe -m wlm.data.generate --params params.yaml --seed 20261211 --split-days 63 12 15 --out <temporary-full-dataset>
  ```

- Retain rows where `ts >= 2026-09-06T00:00:00Z` and
  `ts < 2026-09-29T00:00:00Z`; retain events where `end_time` is after
  `2026-09-14T00:00:00Z` and `start_time` is before `2026-09-29T00:00:00Z`.
  Write only those filtered frames to the destination above. The existing
  `params.yaml` start time is `2026-07-01T00:00:00Z`.
- DVC directory object: `md5:4ce78bf552bc79aebae012e9721d257a.dir`
  (6 files, 1,790,148 bytes), committed in `7ef0f8e`.
- Scoring command, after replacing `<MLFLOW_RUN_ID>` with the recorded ID:

  ```powershell
  .venv\Scripts\python.exe -m wlm.validation.sealed_eval --data-dir data/sealed/independent-20261211 --output reports/success/sealed_evaluation_independent_20261211.json --evaluation-run-id <MLFLOW_RUN_ID> --tracking-uri http://127.0.0.1:5000 --seed 20261211 --evaluation-type sealed_holdout_independent --evaluation-policy docs/SEALED_EVALUATION_INDEPENDENT_20261211.md
  ```

## Result

The scorer was invoked once and stopped at its telemetry-boundary precondition
before feature construction or prediction. The retained telemetry began at
`2026-09-06T00:01:00Z`, one minute after the required context start,
`2026-09-06T00:00:00Z`. MLflow run
`11554bb3e47a431d832551eafed39abe` is `FAILED` with
`sealed_eval_status=failed`; no evaluation report or metrics were produced.
This is a failed evaluation attempt, not a model pass or failure. Do not retry
this seed or run. The original 2026-12-10 evaluation remains unchanged.

## Post-attempt preparation note

The generator can omit the exact context-start minute because it simulates
message loss. The crop used for this attempt retained rows at or after the
boundary but did not include the immediately preceding observation. Any future,
separately authorized evaluation must retain the latest telemetry row at or
before the context start as well as later rows. This note does not authorize
reusing this seed, data, or MLflow run.
