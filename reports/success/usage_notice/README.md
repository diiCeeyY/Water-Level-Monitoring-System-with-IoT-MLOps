# Advance notice of planned water use

**Keep the experiment offline.** On fresh paired simulations the mixed notice
scenario improved timely decisions from 107/135 to 125/135. Ten crossings
still failed (seven late and three missed). Both mixed windows stayed within
one ordinary false episode per week. This is an experiment with an additional
synthetic input. No real booking source is connected.

| Scenario | April timely | July timely | First crossing timely, both | Distinct 6-24 h, both | Ordinary false/week, April / July |
|---|---:|---:|---:|---:|---:|
| Telemetry only | 51/67 | 56/68 | 5/32 | 79/135 | 0.44 / 0.29 |
| Mixed | 61/67 | 64/68 | 23/32 | 98/135 | 0.73 / 0.58 |
| All early, stale on every control | 66/67 | 68/68 | 32/32 | 107/135 | 1.60 / 1.46 |
| All late, stale on every control | 59/67 | 62/68 | 19/32 | 96/135 | 1.53 / 1.46 |

## Assumptions matter

Each pair has a scheduled start chosen before telemetry generation. One
path shifts to tenfold demand on that schedule. The other stays ordinary.
An early booking arrives six hours before use. Late means one hour after
the scheduled start. Booking sizes rotate among 3,900, 4,800, 4,350 and
4,200 L/day. The simulator uses a 3 L/min refill stress configuration.
The booking calendar is synthetic and deliberately tied to the simulated
start. It tests the value of advance information under these assumptions.

In each mixed window the 16 shifted runs have eight early, four late and
four missing notices. The 16 controls have four stale bookings (unreported
cancellations), four cancellations known at receipt and eight without
bookings. These frequencies are experimental assumptions. They are not
estimates of user behavior. The all-early and all-late scenarios apply
the same notices to every ordinary control to stress unreported cancellations.
Cancellations known by receipt reproduce the no-notice decisions exactly.

First crossings in the mixed runs were timely for 16/16 early, 5/8 late
and 2/8 missing notices. The remaining failure was the fourth crossing
of seed 942008. When every early booking remained active on its matched
control, the pre-start vote counts were identical across both paths.
The resulting alert volume exceeded budget in both periods.

## Frozen decision and scoring

The comparator is the [prior offline frequency rule](../draw_frequency/README.md).
At receipt the new branch projects seven separate 24-hour paths from
the current level and pump state. Each uses one prior day of pump-adjusted
draws with planned intervals scaled to the declared daily total. Missing
profiles abstain. The projection uses nominal flow and relay hysteresis.
At least three paths predicting a critical level trigger a risk vote.
All branches share the existing quality gate, reset and six-hour cooldown.

Eight January 2041 calibration pairs selected the vote count. April and
July each used 16 new pairs with six scoring days per run and two days of
follow-up. Standard scoring allows one decision 6-48 hours ahead to cover
multiple crossings. Distinct matching requires separate decisions 6-24
hours before each crossing. The 135 events are clustered within 32 shift
runs. These are offline decisions. The production ETA path, signed
forecast bias, sealed miss and Telegram receipt were not evaluated.
The frozen 26/35 benchmark remains separate.

## Reproduction

Use the installed project and its existing frozen v2 classifier and anomaly
profile in a separate checkout. The commands regenerate development reports.

```powershell
$cache = "$env:TEMP/wlm-usage-notice"
foreach ($stage in "calibration","evaluation","replication") {
    python scripts/study_usage_notice.py $stage --prepare --cache $cache
    if ($LASTEXITCODE -ne 0) { throw "Study failed at $stage" }
}
python scripts/verify_usage_notice.py
```

[Protocol](protocol.json) / [Calibration](calibration.json) /
[Evaluation](evaluation.json) / [Replication](replication.json) /
[First crossing and failure audit](audit.json)
