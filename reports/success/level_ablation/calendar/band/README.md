# Targeted 24-hour forecast adjustment

**Retain the incumbent.** The change reduced signed bias within the target
band in both periods. Across 72 synthetic weeks, bias passes rose from 45 to
48 versus the original guarded calendar model. Five weeks gained a pass and
two lost one. Overprediction failures fell from 15 to 10, while underprediction
failures rose from 12 to 14. Pooled MAE increased from 11.31 to 11.37 pp.
Only 39 weeks passed every gate. No production or registry changes were made.

| Period and method | MAE (pp) | Bias (pp) | Weeks within +/-3 pp | All gates |
|---|---:|---:|---:|---:|
| April incumbent v1 | 12.726 | -1.074 | 23/36 | reference |
| April original guarded | 11.101 | +0.369 | 22/36 | 19/36 |
| April adjusted | 11.229 | -0.289 | 24/36 | 21/36 |
| April full mean | 11.295 | -0.508 | 25/36 | 23/36 |
| July incumbent v1 | 12.812 | -0.900 | 27/36 | reference |
| July original guarded | 11.517 | +0.467 | 23/36 | 18/36 |
| July adjusted | 11.521 | -0.171 | 24/36 | 18/36 |
| July full mean | 11.553 | -0.384 | 24/36 | 17/36 |

The selection used the original frozen LightGBM models. For issue levels
from 60% inclusive to 70% exclusive, it combined the squared-error model
(75%) and absolute-error model (25%). The full mean comparison uses 100%
squared-error predictions in this band. The rule uses no future pump labels.

| In-band results | Origins | Bias before | Bias after | MAE before | MAE after |
|---|---:|---:|---:|---:|---:|
| April | 4,103 | +5.61 | +1.73 | 13.51 | 14.26 |
| July | 4,019 | +6.92 | +3.08 | 15.00 | 15.02 |

Bias means prediction minus observation. Errors are in percentage points.
All 40,262 forecasts outside the band were unchanged, including adjacent
55-60% and 70-75% bands. All 3,886 forecasts issued below 40% matched the
incumbent exactly. This tests accuracy at low issue levels only.

## Protocol

Eight January 2036 calibration seeds selected the weight from five values.
The first priority was weekly bias compliance, followed by all gates passed,
then lower pooled MAE and smaller weight. The frozen rule was evaluated in
April and replicated in July with 12 new seeds per period. Each seed supplied
three weeks after warmup. The 48,384 forecasts overlap and are dependent.
All sequences simulate ordinary operation without injected events.

In every week, the candidate must stay within +/-3 pp bias, beat both
naive and incumbent MAE and preserve low-level MAE. The adjusted model beat
naive in 72/72 weeks and incumbent in 60/72. The worst absolute weekly bias
reached 6.83 pp. The result does not validate a correction for sealed data,
field operation, outages, or warning lead times.

## Reproduction

Use a separate checkout with the installed project, matching cached v1 model
and [frozen calendar artifacts](../README.md). Regeneration rewrites these
development reports.

```powershell
$cache = "$env:TEMP/wlm-calendar-band"
foreach ($stage in "calibration","evaluation","replication") {
    python scripts/study_calendar_band.py $stage --cache $cache --prepare
    if ($LASTEXITCODE -ne 0) { throw "Study failed at $stage" }
}
```

See [protocol](protocol.json), [April results](evaluation.json),
[July results](replication.json), [April predictions](evaluation.csv.gz)
and [July predictions](replication.csv.gz).
