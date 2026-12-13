# Five-minute versus fifteen-minute leak checks

**Keep both schedules offline.** The five-minute version improved detection
speed but confirmed a demand surge as a leak, violating the frozen zero-surge
criterion. Neither schedule can identify leaks beyond the simulated meter.

| Simulated leak before the meter | 15 minutes | 5 minutes |
|---|---:|---:|
| Bursts confirmed within 60 minutes | 27/30 | 29/30 |
| Slow leaks confirmed within 6 hours | 29/30 | 29/30 |
| Median burst delay, minutes | 29 | 14 |
| Median slow delay, minutes | 134.5 | 99.5 |
| Ordinary false episodes, raw / confirmed over 32 weeks | 2 / 1 | 3 / 2 |
| Heavy-use false episodes, raw / confirmed over 24 weeks | 5 / 1 | 8 / 3 |
| Surges confirmed as leaks | 0/36 | 1/36 |

Both schedules met the experimental 90% target for each leak subtype
and the control limits of 0.5 raw and 0.25 confirmed episodes per week.
The fifteen-minute version passed all study criteria on this fresh set.
It fell short for bursts in the [previous study](../README.md).
A single passing set does not establish reliability.

Two bursts moved within deadline on seeds 931004 and 931006. Seed 931003
still took 67 minutes and the slow leak on 931007 took 401 minutes.
The five-minute schedule flagged a surge on seed 932004 at minute 121 and
confirmed at minute 131. The comparison establishes no cause for that error.

## Scope and reproduction

Both schedules used the same fresh simulation paths, counter errors,
dropouts and frozen 25 and 3.5 L/h thresholds. Both require two votes
in three observations. At five-minute cadence, those observations cover
10 minutes instead of 30 and use more overlapping evidence. Only the
loss signal runs more frequently. The existing 15-minute diagnosis is
carried forward until the next one arrives. All shared votes matched.
January 2040 evaluation and April stress used separate synthetic seeds.
When the simulated leak was beyond the meter, both schedules confirmed
0/60. No hardware, production worker or client delivery was tested.

Run in a separate checkout with the original model cache and prior study
artifacts. These commands regenerate [evaluation](evaluation.json) and
[stress](stress.json) using the [frozen settings](../protocol.json).

```powershell
python scripts/study_meter_cadence.py evaluation
python scripts/study_meter_cadence.py stress
```
