# Short-window sustained water loss

**Keep this signal offline.** The detector found sustained loss during all
60 simulated leaks, with 44 confirmations by deadline. It also confirmed loss
during 33 of 36 usage surges. A confirmation means repeated statistical
evidence of loss. It cannot establish the cause or prove a leak.

## Fresh development evaluation

| Signal | Burst by 60 min, first / confirmed | Slow by 6 h, first / confirmed | Ordinary false episodes, first / confirmed |
|---|---:|---:|---:|
| Current batch diagnosis | 0 / 0 | 8 / 4 | 10 / 10 |
| Earlier combined experimental detector | 28 / 24 | 29 / 29 | 37 / 16 |
| Standalone sustained loss | 26 / 20 | 25 / 24 | 10 / 0 |

Each leak column covers 30 events. Ordinary controls span 32 event-free
weeks. New episodes must start during the event. Confirmation requires two
votes in three quarter-hour readings after that start. The standalone
signal eventually confirmed all 60 events. Median delay to confirmation
was 51.5 minutes for bursts and 278.5 minutes for slow leaks. The latest
were 141 and 1,552 minutes respectively. Neither subtype met the experimental
90% timely confirmation target. These are offline signal timings. The replay
did not send notifications or run the worker's cooldown and rearm logic.

## Stress results and decision

| Signal | Raw / confirmed episodes per week at 2.5x demand | Surges flagged / confirmed |
|---|---:|---:|
| Current batch | 4.83 / 4.46 | 2 / 2 |
| Earlier combined | 11.42 / 5.83 | 36 / 35 |
| Standalone sustained loss | 3.08 / 0.33 | 36 / 33 |

The new signal met the study limits of 0.5 raw and 0.25 confirmed episodes
per week in ordinary controls. Both limits failed in the separate 24 weeks
of elevated use (74 raw and 8 confirmed). The 36 scheduled demand surges were
scored separately. If labeled as leaks, 33 confirmed surges would be false
leak alerts. See the [matched telemetry study](../leak_timing/README.md).

## Method

The two frozen LightGBM scores use 30 minutes and five hours of readings.
Only normal or unexpected-consumption diagnoses are eligible. Intervals
containing pump activity or missing measurements are excluded from loss
estimates. The first branch requires a score of 0.995 and a lower quartile
of at least 9 L for smoothed ten-minute losses. The second requires 0.98
and a nonnegative lower quartile for smoothed 45-minute losses. Either can
start a signal. Current batch diagnosis includes persistent Isolation Forest
flags. The earlier comparator combines current leak diagnoses with the prior
experimental scores. The standalone counts are separate from existing alerts.

January 2038 calibration used six event sequences and six controls. The first
20 settings missed the budgets. Another 80 stricter settings were examined
on calibration only. Selection prioritized the weaker subtype's timely count,
then the total, then fewer confirmed and raw false episodes. The detector was
frozen before April evaluation and July stress. Each sequence contributes 28
days. These synthetic tests do not establish field reliability.

## Reproduction

Use a separate checkout with project dependencies, the local v1 anomaly
bundle and the earlier experimental model files. Regeneration writes reports.

```powershell
foreach ($stage in "calibration","evaluation","stress") {
    python scripts/study_sustained_loss.py $stage --prepare --cache "$env:TEMP/wlm-loss"
    if ($LASTEXITCODE -ne 0) { throw "Study failed at $stage" }
}
```

[Protocol and all trials](protocol.json) / [Calibration](calibration.json) /
[Evaluation](evaluation.json) / [Stress](stress.json)
