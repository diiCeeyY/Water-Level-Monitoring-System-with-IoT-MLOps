# Can recent consumption predict a critical crossing before pump failure is visible?

**Development simulation only. Keep the current models and alert policy.**
The paired runs identify a limit on distinguishing a supply outage from
normal operation with the tank sensor alone. They do not establish that
a probabilistic warning is impossible or explain the sealed September miss.

## Matched runs

For each seed the healthy control consumes the same scheduling random
draws before removing the outage. We assert equal per-minute demand and
sensor noise, identical message sequences, timestamps and RSSI, and identical
telemetry up to and including the first pump inflow difference. The simulator
records a measurement before changing the water volume for that minute.
The balance trace is only used for verification. No event labels, future
pump actions or balance fields enter the tank-only decision.

Each 15-day trajectory includes seven days of history, six scoring days and
two follow-up days. The outage lasts 50 hours. Count a prediction issued
after onset and 6 to 48 hours before the crossing as timely, including
the boundaries. False episodes use the existing development matcher.
Warnings before onset cannot earn timely credit here. The healthy-control
rates use six days per seed. Outage false episodes are counted separately.

## Selection on January 2044 only

Estimate demand from the mean withdrawal in the same upcoming clock window
on the previous seven days. Use signed volume differences on valid pump-off
quarter hours. Require 75% coverage per window and four usable windows.
Compare expected withdrawal with the current reserve above 15%. The point
forecasts, conditional fallback and demand policies share quality checks,
cooldown and rearm logic. These are offline comparisons, not worker sends.

The conditional policy adds the existing profile estimate when the point
ETA is absent and two no-flow diagnoses agree. Option 0 adds a second
24-hour demand estimate only under the same confirmation. Options 8, 12,
16 and 24 also allow a demand warning without confirmation over that many
hours if the point ETA is missing.

| Option | Timely / 8 | Healthy false episodes / 48 days | Per week |
| --- | ---: | ---: | ---: |
| 0 | 6 | 0 | 0 |
| 8 | 6 | 3 | 0.44 |
| 12 | 6 | 17 | 2.48 |
| 16 | 8 | 32 | 4.67 |
| 24 | 5 | 34 | 4.96 |

Maximize timely count within one false episode per week, then minimize
false episodes and horizon. Option 0 won. The script writes the choice
and hashes before scoring later periods. No unconfirmed option advanced.

## Fresh evaluation and stress test

| Period | Point ETA | Conditional | Selected | Healthy false episodes per policy |
| --- | ---: | ---: | ---: | ---: |
| April 2044, ordinary demand | 5/15 | 14/15 | 14/15 | 0 in 96 days |
| July 2044, 2.5x demand | 0/16 | 1/16 | 2/16 | 0 in 96 days |

April seed 972000 had no crossing. The conditional and selected policies
each counted one false episode across April outage runs. No policy counted
a false episode on July outages. Every selected failure was late.
The 15 late decisions all had identical healthy and outage telemetry by
the deadline. In April the first pump inflow difference came 149 minutes
after the deadline. In July it came 41 to 246 minutes late for 14 cases.
Every crossing was at least six hours after outage onset. A deterministic
tank-only rule issuing a timely decision in these cases must give the
same decision on its healthy twin. The twins are targeted comparisons,
not estimates of outage prevalence in normal weeks.

See [calibration](calibration.json), [freeze](freeze.json),
[evaluation](evaluation.json), [stress](heavy.json) and the
[deadline audit](deadlines.json). The frozen 26/35 heavy-demand benchmark
is a different protocol and is unchanged.

## Hypothetical additional instrument, separate April 2045 simulations

The ESP32 does not measure upstream availability. To test the value of
such an input, the [simulation](hypothetical.json) converts the known
outage interval to a perfect current status bit. This privileged input
cannot validate a deployable detector. The shadow channel requires two
successive down reports on the 15-minute grid and projected 24-hour use
at least equal to the remaining reserve. It cannot see the remaining
duration. The combined channel simply pools both decision streams,
without shared suppression. The base is option 0 from the prior study.

| Demand and duration, 12 runs each | Crossings | Timely base / switch / combined | False episodes base / switch / combined |
| --- | ---: | ---: | ---: |
| Ordinary, 50 h | 11 | 10 / 11 / 11 | 1 / 1 / 2 |
| 2.5x, 50 h | 12 | 5 / 12 / 12 | 0 / 0 / 0 |
| Ordinary, 2 h | 0 | n/a | 0 / 5 / 5 |
| 2.5x, 2 h | 0 | n/a | 2 / 12 / 13 |

All 23 long-outage crossings had timely switch decisions. The same
channel generated 17 false episodes in 24 short interruptions, or 18
for the combined channel under the episode matcher. These are counts on
targeted stress cases. Do not pool them with ordinary controls or claim
field reliability. The simulated status says nothing about time to repair.
A useful follow-up would require independently available information on
expected restoration time, with explicit tests of delay and wrong estimates.
Do not use the actual future repair time to make predictions.

## Reproduction

Use an isolated checkout with the installed project and the same trusted
cached v1 models. The first two commands regenerate the reports locally.

```powershell
python scripts/study_demand_twins.py
python scripts/study_supply_indicator.py
python scripts/verify_demand_twins.py
python -m pytest tests/unit/test_demand_twins.py
```
