# Six-hour deadline investigation

**Decision: reject the candidate.** It reduced ordinary false alarms, but it warned in time for fewer crossings on fresh simulations. It never produced a timely response to the first crossing after a measurable demand change. No production change or Telegram test was made.

## Three late decisions in the prior development study

The replay reproduced every combined-rule decision and match for all four July 2029 seeds. The last eligible decision grid at or before each deadline is shown below. Times are UTC. The comparison uses the existing 0.900250 logistic threshold and the recurrence branch that requires two matching days and 50% pump duty over 24 hours.

| Seed | Crossing | Last grid | Level | Risk | Prior matching days | Pump duty | Actual decision lead |
|---|---|---|---:|---:|---:|---:|---:|
| 823000 | Jul 12 08:34 | 02:30 | 62.9% | 0.00026 | 0 | 100% | 49 min |
| 823002 | Jul 10 08:22 | 02:15 | 77.0% | 0.00908 | 0 | 16.5% | 22 min |
| 823003 | Jul 10 07:21 | 01:15 | 65.4% | 0.04260 | 0 | 17.5% | 36 min |

All three passed the sensor gate. Neither risk branch fired at these deadlines. The first row concerns a second crossing. The other two concern the first crossing after a tenfold demand jump. Their measured level paths first differed from matched ordinary controls at 00:10 and 00:16. This comparison uses paired simulations for diagnosis only. A real device cannot observe the alternate trajectory.

## Frozen comparison

Both branches use the same simulated 3 L/min pump. The existing comparison combines logistic risk and recurring crossing times. It exceeded the average one-episode/week budget on calibration controls (12 in 48 days). No demand-only addition in the initial search passed both budget and timing criteria. The expanded calibration grid therefore also tested confirmation of logistic risk. Eight January 2030 paired seeds selected three consecutive eligible scores above threshold with immediate risk handling at 25% or less. The recurrence branch is unchanged.

The extra trigger estimates water use from the last five minutes of smoothed volume and integrated pump commands, assuming nominal flow. It requires at least three 15-minute intervals with a loss of 4 L or more in two hours. Two-hour use must reach five times the sum of 10 L and median use at the same time over the preceding seven days. Missing pump records and commands without actual flow can distort this estimate. No scenario label, change time or counterfactual reading enters the trigger.

| April 2030 evaluation, 12 paired seeds | Existing | Candidate |
|---|---:|---:|
| Timely under existing 6 to 48 h matching | 43/51 | 41/51 |
| Timely with decision after first measured difference | 37/51 | 39/51 |
| Timely response to first crossing after measured difference | 0/12 | 0/12 |
| Ordinary false episodes over 72 control days | 19 | 6 |
| Ordinary false episodes per week | 1.85 | 0.58 |
| Decisions on shift runs including pre-change hours | 59 | 98 |

A paired seed shares pre-change telemetry and sensor randomness with its ordinary counterpart. Each simulation has seven warmup days, six days of decisions and two follow-up days. Shift times rotate through 00:00, 00:00, 04:00 and 12:00 UTC on day ten. Only crossings from the shift until the end of the decision window count on shifted runs. The standard measure credits pre-change decisions and allows one decision to cover multiple crossings. The response measure excludes decisions before the first differing measured level. The reference rule here is the previous offline combined rule, separate from the original 26/35 benchmark.

Five first crossings had no 15-minute decision point between the first measurable difference and the six-hour deadline. For these five, the changed and ordinary paths were indistinguishable at all eligible decision times before the deadline. The other seven had 2 to 10 eligible decisions. Their maximum demand score was 3.504 versus 5 required and their maximum logistic score was 0.445 versus 0.900250 required. The first group needs earlier information, such as a planned-use schedule, for a warning specific to the change. The second group remains a detection challenge.

Eight July 2030 outage simulations on the same pump gave 7/8 timely for each method. Restricting decisions to those after outage onset gave 6/8 and 7/8 respectively. One lead fell from 3.48 to 2.98 hours. These are offline decision times with no delivery evidence.

## Reproduction

Use a separate checkout with the installed project, frozen v2 classifier and local anomaly profile. The scripts write development reports and cache synthetic features.

```powershell
$cache = "$env:TEMP/wlm-shift-deadlines"
python scripts/prepare_shift_windows.py trace --cache $cache
foreach ($stage in "calibrate","evaluate") {
    python scripts/prepare_shift_windows.py $stage --cache $cache
    python scripts/study_shift_deadlines.py $stage --cache $cache
}
python scripts/shift_outage_check.py
python scripts/audit_shift_deadlines.py --cache $cache
```

Evidence includes [original deadlines](trace.json), [calibration protocol](protocol.json), [calibration results](calibrate.json), [fresh comparisons](evaluate.json), [first deadlines](first_deadlines.json) and [outage stress](outage.json).
