# Independent sealed-holdout evaluation

Frozen 2026-12-10 before generating this dataset.

## Purpose and limits

This is a fresh synthetic draw after the separate `20261211` attempt stopped
before prediction because its crop omitted the telemetry row at or before the
context boundary. That attempt remains failed and consumed; it will not be
reused. This test does not replace or erase the complete `20261210` result,
which remains **FAIL**. Report all three records distinctly.

## Frozen evaluation

- Seed: `20261212`. Do not retry this seed or choose another based on results.
- Use the existing `params.yaml`, tank configuration, and generator. Generate
  90 days with split durations `[63, 12, 15]`; test days are 76–90.
- Retain the latest telemetry row at or before the 8-day context start, plus
  all telemetry after that boundary and before the test end. Retain event
  labels overlapping the test interval only.
- Destination: `data/sealed/independent-20261212/`, containing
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
  tagged with evaluation type `sealed_holdout_independent`, seed `20261212`,
  the candidate run IDs above, and this policy path. Record its ID here before
  generation.
- Use the unchanged acceptance criteria and reporting rules in
  [SEALED_EVALUATION.md](./SEALED_EVALUATION.md). Do not tune candidates or
  gates after scoring.
- Score exactly once. If scoring fails, preserve that outcome and do not retry.
  If there are no critical crossings, early warning is **NOT VERIFIED**.

## Exact run record

- Dedicated MLflow evaluation run ID: `6309837c8b4d4595beb9edcf62806ab8`.
- Generate and crop with the tested preparation CLI:

  ```powershell
  .venv\Scripts\python.exe -m wlm.validation.prepare_sealed --params params.yaml --seed 20261212 --split-days 63 12 15 --out data/sealed/independent-20261212
  ```

- With the existing `params.yaml` start time, the context boundary is
  `2026-09-06T00:00:00Z`, the test starts at `2026-09-14T00:00:00Z`, and the
  test ends at `2026-09-29T00:00:00Z`. The preparation CLI includes the last
  generated observation at or before the context boundary, even when simulated
  message loss removes the exact boundary minute.
- Preparation code commit: `22a2399`. DVC directory object:
  `md5:59de545cbe52e68507800c905439a3f3.dir` (8 files, 2,425,467 bytes),
  committed in `8d8fa7a`.
- Scoring command, after replacing `<MLFLOW_RUN_ID>` with the recorded ID:

  ```powershell
  .venv\Scripts\python.exe -m wlm.validation.sealed_eval --data-dir data/sealed/independent-20261212 --output reports/success/sealed_evaluation_independent_20261212.json --evaluation-run-id <MLFLOW_RUN_ID> --tracking-uri http://127.0.0.1:5000 --seed 20261212 --evaluation-type sealed_holdout_independent --evaluation-policy docs/SEALED_EVALUATION_INDEPENDENT_20261212.md
  ```

## Result

The corrected dataset was scored once. The result is **FAIL**: both horizons
beat the best naive MAE and meet the low-level MAE gate, but one of four
critical crossings had no qualifying early warning. The separate normal-bias
gate passed at 6 h and failed at 24 h.

| Horizon | Model MAE | Best naive MAE | Low-level MAE vs naive | Normal bias |
|---|---:|---:|---:|---:|
| 6 h | 14.00 pp | 18.63 pp | 23.26 vs 28.95 pp | -0.47 pp (limit ±2, pass) |
| 24 h | 22.39 pp | 29.92 pp | 30.18 vs 42.96 pp | -12.28 pp (limit ±3, fail) |

Critical crossings were at 2026-09-15 22:06 (no alert), 2026-09-17 15:18
(9.55 h warning), 2026-09-18 11:02 (29.28 h warning), and 2026-09-26 08:52
(12.37 h warning). False alarms were 0.00 episodes/week. The first crossing
miss keeps the six-hour warning criterion and overall acceptance at **FAIL**.

The full report is `reports/success/sealed_evaluation_independent_20261212.json`;
MLflow run `6309837c8b4d4595beb9edcf62806ab8` is `FINISHED` with metrics and the
JSON artifact recorded. This result is additional evidence only: the
2026-12-10 evaluation remains unchanged and **FAIL**, and the 2026-12-11 attempt
remains an unscored preparation failure.
