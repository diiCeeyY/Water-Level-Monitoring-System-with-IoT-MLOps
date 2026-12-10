# Replacement sealed-holdout evaluation

Frozen 2026-12-10, after a development-data preflight of the repaired scorer and
before generating replacement holdout data.

## Reason for replacement

The original seed-20261 holdout remains consumed. Its one allowed attempt ran
forecast inference but failed during alert replay because the scorer did not
attach `volume_l` to serving features. The defect is fixed and the full scoring
pipeline passed using the existing development dataset. No development metrics
were retained or logged. The original MLflow runs remain tagged as failed; do
not reset or reuse those tags for another attempt.

## Frozen replacement

- Candidate aliases must still resolve to the exact versions and run IDs in
  [SEALED_EVALUATION.md](./SEALED_EVALUATION.md). No training, tuning, or
  candidate changes are allowed.
- Seed: `20261210`. This is fixed before generation; do not retry or select a
  seed based on results.
- Generate 90 days with split durations `[63, 12, 15]`.
- Retain generated days 76–90 and the preceding 8 unscored context days under
  `data/sealed/replacement-20261210/`. Keep the consumed original holdout
  untouched.
- DVC-track the updated `data/sealed/` directory before scoring.
- The replacement gets one dedicated MLflow run in the
  `wlm-sealed-evaluation` experiment. That evaluation run stores references to
  the frozen candidate runs, seed, metrics, and report. The original failed
  candidate-run tags are preserved.
- Dedicated evaluation run ID: `4a007a9da0f74daa96d9cd56e3081f07`. This run
  has not started scoring and is the only allowed run for this replacement.
- Score once with
  `python -m wlm.validation.sealed_eval --data-dir data/sealed/replacement-20261210 --output reports/success/sealed_evaluation_replacement_20261210.json --evaluation-run-id 4a007a9da0f74daa96d9cd56e3081f07 --tracking-uri http://127.0.0.1:5000`.
  The scorer refuses to overwrite an existing report and refuses a second
  attempt on the replacement MLflow evaluation run.
- Expected report:
  `reports/success/sealed_evaluation_replacement_20261210.json`.

All acceptance criteria, bias thresholds, outage definition, and false-alarm
reporting rules are unchanged from [SEALED_EVALUATION.md](./SEALED_EVALUATION.md).
A failed replacement is final; do not tune, change gates, or generate another
seed.
