# Frozen demand-adaptive reserve evaluation

Reject this candidate. In eight heavy-demand outage runs it produced seven
critical crossings versus four for the 35% baseline and five for fixed 50%.
One adaptive crossing occurred within six hours of outage onset.

A separate 14-day January 2048 training simulation supplied telemetry for
each seed and demand factor. Signed quarter-hour volume losses exclude
pump-active or invalid intervals. Mean loss by UTC quarter-hour predicts
the next six hours. The start threshold is 15% plus predicted consumption
as a fraction of tank capacity, bounded to 35-80%. Stop stays at 90%.
The fitted schedules were frozen before April 2048 evaluation. No threshold
was selected on the results. Actual thresholds ranged from 35 to 59.28%.

There are 32 fresh scenarios with three policies each (96 trajectories).
Each group below contains eight six-day scoring windows. Seven warmup days
and two follow-up days surround scoring. Demand and sensor noise are
asserted equal across policies within each scenario. Healthy and outage
arms sharing a seed are not asserted identical to one another.

| Group | Policy | Scored crossings | Pump starts | Relay-on minutes |
| --- | --- | ---: | ---: | ---: |
| Ordinary healthy | 35 / 50 / adaptive | 0 / 0 / 0 | 33 / 46 / 33 | 562 / 576 / 562 |
| Ordinary outages | 35 / 50 / adaptive | 2 / 1 / 2 | 99 / 151 / 99 | 1183 / 2053 / 1183 |
| Heavy healthy | 35 / 50 / adaptive | 0 / 0 / 0 | 80 / 110 / 94 | 1392 / 1407 / 1392 |
| Heavy outages | 35 / 50 / adaptive | 4 / 5 / 7 | 167 / 253 / 245 | 2210 / 3284 / 2870 |

The seven adaptive heavy crossings occur in seven distinct scenarios.
These are all crossings within the scoring window, including healthy arms.
Changing pump timing changes reserve at outage onset. Larger start thresholds
did not monotonically reduce crossings across these trajectories. The
specific cycle mechanism needs further evidence; no causal attribution to
a particular phase is established by this table.

The simulator now accepts an optional per-minute start-threshold schedule.
The default path remains unchanged. Tests verify constant-schedule
equivalence, invalid-input rejection and prefix invariance when future
schedule values change. Sixteen focused generator tests passed.

No hardware firmware, active pump settings, forecasts, alert rules, sealed
evaluations or Telegram delivery were changed. Preventing a crossing is
distinct from providing timely warning for the crossings that remain.
The historical warning benchmark remains 26/35. This fixed learned
daily schedule does not test adaptation to a new consumption regime.

See [results.json](results.json). Reproduce with the project dependencies:

```powershell
python scripts/study_adaptive_reserve.py
python -m pytest tests/unit/test_reserve_schedule.py tests/unit/test_data_generator.py
```
