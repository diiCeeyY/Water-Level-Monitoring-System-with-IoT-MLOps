# Draw frequency and sudden demand changes

**Keep this candidate offline.** The April gain in timely decisions did not
repeat in July. Both periods met the ordinary false-alarm budget for the
candidate. Neither met the six-hour requirement. No delivery test was attempted.

| Development period and method | Timely | After measurable change | First response after change | Distinct 6-24 h | Ordinary false episodes per 96 days (weekly) |
|---|---:|---:|---:|---:|---:|
| April, previous combined | 52/66 | 48/66 | 2/16 | 33/66 | 20 (1.46) |
| April, confirmation only | 47/66 | 45/66 | 0/16 | 30/66 | 6 (0.44) |
| April, confirmation plus frequency | 55/66 | 53/66 | 3/16 | 40/66 | 6 (0.44) |
| July, previous combined | 49/60 | 42/60 | 2/16 | 31/60 | 29 (2.11) |
| July, confirmation only | 42/60 | 39/60 | 1/16 | 27/60 | 7 (0.51) |
| July, confirmation plus frequency | 49/60 | 46/60 | 2/16 | 38/60 | 7 (0.51) |

The previous combined method uses frozen logistic risk and historical crossing
times. Confirmation requires three eligible high scores unless level is at most
25%. The additional branch estimates draw frequency from pump-adjusted volume
changes, capped at three estimated draws per 15 minutes. It compares the last
1, 2 and 4 hours against corresponding intervals on up to seven preceding days.
The score approximates a fourfold increase in a Poisson rate. The pump estimate
assumes 3 L/min while commanded on. No outage claim follows from these runs.

Eight January 2034 simulated pairs selected 16 from seven thresholds under
the one-episode/week budget. No setting produced a timely first response on
calibration. The selected setting passed the relative comparison in April.
In July it tied the previous combined rule on first responses and total timely
crossings, failing the requirement for more first responses. The confirmation
comparator alone produced the same ordinary episode counts as the candidate.
The frequency branch added timely decisions relative to confirmation alone.

Each evaluation used 16 fresh pairs with seven warmup days, six decision days
and two days of follow-up. One path switches to tenfold demand on day ten at
00, 00, 04 or 12 UTC in rotation. The other stays ordinary. Standard scoring
allows a decision 6-48 hours ahead to cover several crossings, including
decisions before the shift. The after-change counts exclude warnings before
the first observed level difference. Distinct matching uses each warning once.
The 32 pairs are the scenario units. Crossings within each run are dependent.

## First deadlines

In 13/32 pairs every input in the recorded decision grid matched the ordinary
control through the first six-hour deadline. A deterministic rule using only
these inputs would make the same decision on both paths at that time.
None of the ordinary controls crossed. The candidate warned for 10/32 first
crossings by standard scoring. Five had an identical timely decision on the
ordinary control. Just 5/19 with an observable opportunity received a timely
post-change decision. Of 126 total crossings, 22 lacked a timely decision.
This does not establish the cause of any sealed miss.

A useful next test would supply independent, timestamped planned-use notices
before demand rises, including late, missing and cancelled plans. This would
require a real source for those notices. Simulation labels cannot substitute
for a notice available at decision time.

## Reproduction

Use a separate checkout with the installed project, original frozen v2 model
and local anomaly profile. These commands regenerate the development reports.

```powershell
$cache = "$env:TEMP/wlm-draw-frequency"
python scripts/study_draw_frequency.py calibrate --prepare --cache $cache
python scripts/study_draw_frequency.py evaluate --prepare --cache $cache
python scripts/replicate_draw_frequency.py --cache $cache
python scripts/audit_draw_frequency.py --cache $cache
```

See the [protocol](protocol.json), [calibration](calibrate.json),
[evaluation](evaluate.json), [replication](replicate.json) and
[first-deadline audit](audit.json). These comparisons are separate from the
frozen 26/35 heavy-demand benchmark.
