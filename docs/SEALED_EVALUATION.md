# Frozen sealed-holdout evaluation

Frozen 2026-12-10 before generating or scoring the holdout.

## Candidate

Evaluate the registered MLflow champions, without reloading or changing the running API:

| Model | Frozen version | MLflow run |
|---|---:|---|
| `wlm-forecast-6h` | 2 | `d6b1f595469c4faaabcd920732e55b54` |
| `wlm-forecast-24h` | 2 | `d3c227ba8314471b84533739891e0a59` |
| `wlm-anomaly-iforest` | 1 | `f9f212d4674d4a9abe7e9134a7754c04` |

The running API still serves forecast versions 1/1; this evaluation freezes the
registered champions above and does not change live serving. No new features,
sample weights, objective changes, or bias corrections are part of this candidate.

## Holdout construction

- Seed: `20261`; do not retry or replace the seed based on results.
- Generate 90 days from the frozen `params.yaml` and tank configuration with
  `python -m wlm.data.generate --params params.yaml --seed 20261 --split-days 63 12 15 --out data/sealed`.
- The split durations `[63, 12, 15]` allocate events to the sealed test interval
  of generated days 76–90; this is separate from the training splitter's
  7-day warm-up.
- Keep only the test interval plus the 8-day unscored telemetry context required
  for serving features. Event labels are retained only for events overlapping
  the test interval.
- Store the result under `data/sealed/` and track it with DVC. Training and
  tuning commands must reject paths under `data/sealed/`.
- The holdout can be scored once for this frozen run set. The MLflow runs are
  marked `sealed_eval_started` before scoring and `sealed_eval_done` on success.
- Run the scorer exactly once with
  `python -m wlm.validation.sealed_eval --tracking-uri http://127.0.0.1:5000`.

## Attempt status

The one allowed attempt ran on 2026-12-10. Forecast predictions were computed,
but production-alert replay stopped with `KeyError: volume_l` before the scorer
could write its report. The attempt is marked failed in MLflow and is considered
consumed; do not retry or change the seed. The missing output metrics are
**NOT VERIFIED**, not a model pass or failure. The scoring bug was fixed in code
after the attempt, but the frozen holdout was not read or scored again.

## Frozen acceptance criteria

1. For both horizons, model MAE is strictly below the best of persistence and
   seasonal-naive MAE on the same sealed rows.
2. For both horizons, MAE on rows with `level_now < 40%` is no worse than the
   best naive baseline on those same rows.
3. On non-outage target rows, absolute mean bias (`prediction - actual`) is at
   most 2 percentage points for 6 h and 3 percentage points for 24 h. An
   outage is a target timestamp from the labelled outage start through 6 h
   after its end. Report outage metrics separately; they are not bias-gated.
4. Every critical crossing in the sealed interval has a production-rule alert
   at least 6 h beforehand. If there are no critical crossings, this criterion
   is **NOT VERIFIED**, not a pass.
5. Report false alarm episodes per week for `LEVEL_LOW_PREDICTED`,
   `AUTONOMY_LOW`, and `PUMP_NO_FLOW` against the existing 1/week target.
   Count an alert as false when it is outside every crossing window
   (48 h before through 12 h after); group false alert starts less than 6 h
   apart into one episode. This is reported, not an additional acceptance gate.

Also report the former pooled absolute-bias `<= 2 pp` gate for both horizons
as a diagnostic only. It is not a promotion criterion under this frozen,
regime-aware evaluation. This change is documented before looking at the sealed
results because the prior regime analysis showed the pooled statistic was
dominated by outage episodes.

Do not tune or change these criteria after scoring. Record all failures,
including the pooled-bias diagnostic, in the sealed evaluation report.
