# Simulated second meter for leak detection

**Keep the detector offline.** The new meter separated legitimate demand
from losses between the tank and the meter in this simulation. Rapid leaks
fell one timely confirmation short of the experimental 90% target. A leak
beyond the meter is a blind spot because it contributes to metered demand.

| Tank and meter arrangement | Burst by 60 min, flag / confirmed | Slow by 6 h, flag / confirmed | Surges flagged / confirmed |
|---|---:|---:|---:|
| Tank only, generic loss | 27 / 19 | 26 / 25 | 36 / 36 |
| Tank, then leak, then meter | 30 / 26 | 29 / 29 | 0 / 0 |
| Tank, then meter, then leak | 0 / 0 | 0 / 0 | 0 / 0 |

Each leak column covers 30 events. The surge test covers 36 different
events. The tank-only comparator is the frozen [generic loss detector](../sustained_loss/README.md).
Its positive signals indicate loss, not proof of a leak. Both meter
placements use the same tank telemetry and meter noise sequence.

| Control period | Tank only, raw / confirmed | Either meter placement, raw / confirmed |
|---|---:|---:|
| 32 ordinary weeks | 3 / 0 | 2 / 0 |
| 24 weeks at 2.5 times ordinary demand | 77 / 10 | 2 / 0 |

These are episode counts. Both meter placements met the limits of 0.5 raw
and 0.25 confirmed episodes per week separately on each set of controls.
A zero count over these periods cannot establish a zero long-term rate.

## Method

The simulated meter reports cumulative liters over completed minutes.
It has a fixed per-run gain error drawn uniformly from -2% to +2%, 2%
relative Gaussian noise on each draw, 0.1 L rounding, 1% random message
loss and five 12-minute gaps per sequence. These are design assumptions.
The generator supplies flows only to the simulated meter and event labels
only to evaluation. No physical meter was installed.

With the pump off, tank volume plus metered cumulative use should stay
approximately constant unless water leaves through an unmetered path.
The detector compares trailing five-minute averages 15 minutes apart and
15-minute averages two hours apart. Windows spanning a pump command or
missing tank data are excluded. Each average permits one missing meter
sample and the latest reading is required. Sensor fault diagnoses and
pump faults suppress this signal. The simulated clocks are synchronized.

January 2039 calibration used 6 event sequences and 6 controls. Of 25
threshold pairs, selection favored timely confirmations for the weaker
subtype, then total timely confirmations, then fewer false episodes. The
frozen thresholds were 25 and 3.5 L/h. April evaluation used 10 event
sequences and 8 controls. July stress used 6 surge sequences and 6 heavy
controls. Each sequence supplies 28 scored days. Only new episodes during
an event count. Confirmation needs two votes in three 15-minute readings.

## Five late confirmations with the leak before the meter

All 60 leaks eventually received confirmation. Three bursts had only one
usable fast estimate by deadline. Another had votes at minutes 5 and 50,
too far apart for confirmation. The four confirmations took 65, 74, 73
and 69 minutes. The slow case had only three usable slow estimates by
six hours, all below threshold, and confirmed at minute 452. See the
[deadline traces](late.json). A separate experiment could test denser
decision times with the same evidence windows and false-alarm budgets.

This experiment measures simulated decisions only. It does not verify
Wokwi communications, production inference or Telegram delivery. It
does not change the original single-sensor acceptance result.

## Reproduction

Run from a separate checkout with the installed project, original local
anomaly bundle and prior sustained-loss artifacts. Regeneration writes
reports in this directory.

```powershell
$cache = "$env:TEMP/wlm-outlet-study"
foreach ($stage in "calibration","evaluation","stress") {
    python scripts/study_outlet_meter.py $stage --prepare --cache $cache
    if ($LASTEXITCODE -ne 0) { throw "Study failed at $stage" }
}
python scripts/verify_outlet_meter.py --cache $cache
```

[Protocol](protocol.json) / [Calibration](calibration.json) /
[Evaluation](evaluation.json) / [Stress](stress.json)
