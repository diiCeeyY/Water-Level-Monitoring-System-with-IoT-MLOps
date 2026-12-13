# Leak detection study

**Decision: keep the candidate offline.** The revised detector caught both types of leak sooner. It exceeded the study's allowance for added false episodes and confused sustained demand with leaks. No service, worker, registry, threshold or notification policy was changed.

## Untouched synthetic development evaluation

Eight May 2028 scenarios contained 24 bursts and 24 slow leaks. Six independent event-free controls contributed 24 weeks. Each cell for a leak type gives timely first flags / timely confirmations out of 24. A confirmation requires two votes on the last three 15-minute grids. Only new episodes during the event count. The first flag and both votes must follow onset.

| Offline method | Burst within 60 min | Slow within 6 h | False episodes | False confirmed episodes |
|---|---:|---:|---:|---:|
| Current batch rules with Isolation Forest | 0 / 0 | 4 / 3 | 9 | 6 |
| Previous combined experimental rule | 22 / 20 | 20 / 20 | 268 | 216 |
| Revised candidate | 23 / 21 | 23 / 22 | 24 | 10 |

The candidate eventually flagged all 48 leaks. Its 10 confirmed false episodes are 0.42/week versus 0.25/week for the current rules. Added raw episodes count starts in the candidate-only signal after removing current flags. This counts 16 episodes (0.67/week), exceeding the preselected 0.5/week research limit. The net increase in confirmed episodes was 4 (0.17/week), within the 0.25/week allowance. These study limits are separate from the predicted-low warning policy. Diagnostic confirmations do not measure Telegram delivery.

## Why the alarm rate matters

On ordinary calibration controls, the previous slow rule fired on 1,093 grid points, the burst rule on 15, before priority filtering. The slow rule tests a low quantile of half-hour losses. Repeated household draws can keep that statistic positive. The revision measures how smooth and persistent the decline is over multiple lags, excludes pump and missing-data intervals, and adds two LightGBM scores only for normal or unexpected-consumption rows.

During 16 additional event-free weeks at 2.5 times demand, the revised candidate produced 97 confirmed false episodes versus 76 for current rules. On separate demand surges it flagged 24/24 as leaks and confirmed 23/24. The current method flagged 2/24 and confirmed none. These stress counts are excluded from ordinary rates.

Three paired simulations at 90, 120 and 140 L/h for three hours produced exactly equal telemetry for a leak and an equal demand surge. Each pair used the same seed and timing. The balance traces verified that the injected volumes were attributed to different causes. See [matched pairs](matched_causes.json). A tank reading alone cannot distinguish these pairs. For a future test, use an independent meter downstream of the possible leak, or a verified no-use interval. Until then, a generic sustained-loss warning could be evaluated separately without claiming a confirmed leak.

## Protocol and reproduction

January fit, March calibration, May evaluation and July stress used disjoint seeds. Thresholds of 0.98 for burst and 0.95 for slow were frozen before evaluation. See [protocol](protocol.json), [calibration](calibrate.json), [evaluation](evaluate.json) and [stress](stress.json). These are classifier scores. The comparison uses batch diagnoses with the cached v1 anomaly bundle and does not verify API or live alert behavior.

Run from the repository root with the project installed and the v1 anomaly cache available. The verifier checks the saved results without retraining. Regeneration writes files in this directory, so use a separate checkout to preserve the original evidence.

```powershell
python scripts/verify_leak_study.py
foreach ($stage in "fit","calibrate","evaluate","stress") {
    python scripts/study_leak_timing.py $stage --cache "$env:TEMP/wlm-leak-study"
    if ($LASTEXITCODE) { throw "Leak study failed" }
}
python scripts/check_leak_ambiguity.py
python scripts/verify_leak_study.py
```
