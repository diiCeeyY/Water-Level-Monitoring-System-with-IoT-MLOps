# 24-hour forecast with local calendar inputs

**Keep the incumbent.** Across 16 fresh synthetic sequences the guarded
candidate lowered pooled MAE from 12.37 to 10.57 percentage points. It beat
the naive MAE in 48/48 weeks and the incumbent in 44/48. Only 36 weeks passed
every gate. Weekly bias compliance improved in July and declined in October.

| Window and method | MAE | Signed bias | Low MAE | Weeks within +/-3 pp | Worst absolute weekly bias | All gates |
|---|---:|---:|---:|---:|---:|---:|
| July incumbent | 12.48 | -0.29 | 8.26 | 16/24 | 6.42 | reference |
| July unguarded | 10.45 | +0.63 | 6.33 | 20/24 | 4.00 | 16/24 |
| July guarded | 10.65 | +1.02 | 8.26 | 19/24 | 4.70 | 19/24 |
| October incumbent | 12.26 | -0.97 | 8.36 | 19/24 | 7.34 | reference |
| October unguarded | 10.38 | +0.08 | 6.98 | 18/24 | 4.12 | 10/24 |
| October guarded | 10.48 | +0.43 | 8.36 | 17/24 | 4.85 | 17/24 |

Bias means forecast minus observation. Naive MAE was 24.08 and 23.03 pp.
The unguarded model improved pooled low-level error but worsened it in
13/48 weeks. The guard reproduced all 2,467 incumbent forecasts issued
below 40% exactly. It uses the incumbent through 40%, increases the weight
of the new forecast linearly to 50% level and then uses it exclusively.
This protects low **issue levels**. It does not guarantee a good prediction
of future critical crossings.

## Design

The simulation uses ordinary event-free operation. Each sequence has seven
days of history, three scored weeks and two follow-up days. Targets are
checked by timestamp at issue plus 24 hours. Fifteen-minute forecasts overlap,
so the 32,256 scored origins are dependent. The two windows each contain
eight independently seeded sequences. Each sequence contributes three weeks.

January 2035 supplied 24 training seeds. LightGBM used current level, two
pump summaries, two recent outflow summaries, sine and cosine of local time,
and weekend indicators at issue and target time in Africa/Casablanca.
April calibration on six other seeds selected pure absolute-error loss from
five combinations of absolute- and squared-error predictions. Calibration
passed 15/18 weeks. The same frozen artifacts and weight were used in July
and October. The weekly gates require absolute bias at most 3 pp, lower MAE
than both naive and incumbent, and no increase in low-level MAE. The raw
model is a diagnostic comparison. Training data and features both changed,
so the gain cannot be attributed to the calendar alone.

These results do not establish field performance, drift robustness, sealed
bias correction or warning delivery. No deployment or registry change.

## Reproduction

In a separate checkout with the installed project and matching local 24-hour
bundle, regenerate the development artifacts with the following commands.

```powershell
$cache = "$env:TEMP/wlm-calendar-study"
foreach ($stage in "fit","calibration","evaluation","replication") {
    python scripts/study_calendar_level.py $stage --cache $cache --prepare
    if ($LASTEXITCODE -ne 0) { throw "Study failed at $stage" }
}
```

See [protocol](protocol.json), [models](models.json.gz), [evaluation](evaluation.json),
[replication](replication.json), [July predictions](evaluation.csv.gz) and
[October predictions](replication.csv.gz).
