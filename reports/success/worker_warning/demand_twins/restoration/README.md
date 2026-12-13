# Does an estimated repair time help the six-hour warning?

**Offline only. No promotion.** The repair notice reduced false episodes from
21 to 11 versus immediate use of the simulated supply switch, but timely
warnings fell from 20/22 to 18/22. Two deadlines preceded the outage.
The device currently has neither an upstream status sensor nor a repair feed.

## Design

We assigned a job category before generating each outage. The nominal
restoration estimate was 2, 12 or 36 hours from the first down observation.
The simulator sampled actual durations within 1-4, 6-18 or 28-52 hours,
respectively. These ranges encode highly informative job categories by
design. They are assumptions, not measured reliability. The estimate never
uses the sampled repair time. A perfect current status bit is synthesized
from the event interval, as in the [parent study](../README.md). The
algorithm sees current and past bits only. There is no real supply feed.

Every policy retains the parent study's tank-only option 0. Added alerts
are independent shadow decisions, without shared cooldown with the base.
Immediate requires two consecutive 15-minute down observations, valid
telemetry and projected 24-hour consumption covering the reserve above 15%.
The wait policy delays the extra channel until a fixed elapsed time from
first observed down. A notice may bypass that wait when received and at
least six hours of repair time are still forecast. Recovery resets the
clock. The estimate is a duration filter, not a predicted crossing time.

Each run has seven warmup days, six scored days and two follow-up days.
The six strata combine the three job types with ordinary and 2.5x demand.
On [January 2046 calibration](calibration.json) we used four seeds per
stratum. For each policy family, reject waits above one false episode/week
on ordinary demand. Maximize timely counts across all strata, break ties by
fewer false episodes, then shorter wait. Candidates were 1, 2, 4 and 6 hours.
The [frozen choices](freeze.json) were one hour alone and four hours with
a notice after 30 minutes. Both gave 8/11 timely and respectively 8 and 5
false episodes. These choices were saved before the July evaluation.

## July 2046 evaluation

Eight new seeds per stratum, 48 runs and 22 outage crossings. Match the
earliest decision during the 48 hours before crossing at or after onset.
A lead of exactly 360 minutes qualifies. Count late and missing decisions
as failures. For false episodes the repository matcher excludes decisions
within 48 hours before or 12 hours after any crossing and groups remaining
decisions separated by at most six hours. The rates depend on the simulated
mix of one outage per six scoring days and cannot establish field rates.

| Policy including base | Timely / 22 | False episodes across 48 runs |
| --- | ---: | ---: |
| Tank only | 6 | 4 |
| Immediate switch | 20 | 21 |
| One-hour wait | 16 | 19 |
| Nominal notice after 30 min, four-hour fallback | 18 | 11 |
| Notice delayed four hours | 11 | 10 |
| All estimates two hours | 11 | 10 |
| All estimates 36 hours | 18 | 21 |
| No notice, four-hour fallback | 11 | 10 |

Comparing the nominal notice with the same four-hour fallback without
notices isolates seven additional timely decisions and one extra false
episode. Compared with immediate, all ten avoided false episodes were
in short outages (11 down to 1, no crossings). Nominal notices yielded
6/6 timely with 11 false episodes in 144 ordinary-demand days (0.535/week)
and 12/16 timely with zero false episodes in 144 heavy-demand days.
The immediate switch also stayed within the ordinary budget (0.632/week).
Weekly budget compliance alone does not justify the added delay.

## Four late notice decisions

| Seed | Deadline relative to onset, min | Immediate lead, min | Notice lead, min |
| --- | ---: | ---: | ---: |
| 992033 | +20 | 360 | 345 |
| 992034 | -14 | 322 | 307 |
| 992039 | -188 | 145 | 145 |
| 992043 | +36 | 369 | 354 |

All four were under heavy demand. For the two positive offsets the notice
cost one grid step. For the other two, even a warning at outage onset
would arrive too late. A policy relying on onset cannot cover those cases.
An independent pre-outage warning or earlier demand-risk decision would
be needed, and the latter can also warn on healthy tanks. Keep all 22
crossings in the denominator. None of this changes the separate 26/35
benchmark, explains the sealed miss or verifies Telegram delivery.
The 360-minute immediate decision has no margin for delivery latency.

See [all decisions](evaluation.json) and [paired deadlines](deadlines.json).
Reproduce from a development checkout with project dependencies and the
original cached v1 bundles. The scripts rewrite the local study reports.

```powershell
python scripts/study_restoration.py
python scripts/verify_restoration.py
python -m pytest tests/unit/test_restoration.py
```
