# Does checking the pump more often prevent late warnings?

Keep the existing schedule. Five-minute checks brought the first decision
forward on 19 of 23 fresh crossings and tied on four. The median gain was
10 minutes, but the same two crossings missed the six-hour deadline.

| Development set | Timely at 15 min | Timely at 5 min | False episodes per schedule in ordinary controls |
| --- | ---: | ---: | ---: |
| [January 2043](evaluation.json) | 11/11 | 11/11 | 0 in 72 days |
| [April 2043](replication.json) | 10/12 | 10/12 | 0 in 72 days |

Of 24 outage runs, seed 961000 had no crossing. Both schedules raised one
false episode in that run. No other outage run had a counted false episode.
The [paired leads](paired.json) are minutes from the earliest decision after
outage onset within 48 hours before crossing. Each row represents one
crossing. The 15-minute schedule is slow and the 5-minute schedule is fast.

## Two different blocks at the deadline

All times below are UTC. Both final five-minute observations before the
respective deadlines passed sensor checks and lacked a point forecast ETA.

* 962002 crossed on April 13 at 10:39. At 04:35, four minutes before the
  deadline, no flow was confirmed, but the profile estimated 26 hours to
  critical, above the 24-hour cutoff. At 04:55 it estimated 20 hours and
  warned with 5 h 44 min left. The slower schedule gave 5 h 39 min.
* 962003 crossed on April 12 at 20:27. At 14:25, two minutes before the
  deadline, no flow was undiagnosed. The fallback therefore never computed
  an ETA at that tick. Both schedules warned at 16:30 with 3 h 57 min left.

In the separate [old development replay](diagnostic.json), the slower
schedule reproduced the July 2042 decision for 953001 at 15:45.
The faster schedule warned at 15:30, raising lead from 5 h 53 min to
6 h 08 min. This example motivated the test and is excluded from the totals.

## Design and limits

Each fresh set used 12 seeds with a 50-hour supply outage and 12 ordinary
controls with matching seeds. Each simulation had seven days of warmup,
six scored days and two follow-up days. Both schedules shared telemetry.
Point forecasts ran every 15 minutes. Between forecasts the fallback used
the last ETA availability and recomputed trailing 15-minute pump features.
Two consecutive no-flow diagnoses were required. At five minutes the
windows overlap by ten minutes. Two negative steps to rearm also take
less time. The six-hour cooldown stayed fixed.

This offline simulation tests the conditional fallback from the
[parent study](../README.md). It does not measure Telegram receipt,
change the frozen heavy-demand benchmark or explain the sealed miss.
Before changing policy, test whether demand estimates available before
pump activation can identify risk on fresh data with ordinary controls.

## Reproduction

From the project root with the project installed and the same cached v1
models, run the following commands. The scripts rewrite local reports.

```powershell
foreach ($stage in "diagnostic","evaluation","replication") {
    python scripts/study_pump_cadence.py $stage
}
python scripts/verify_pump_cadence.py
python -m pytest tests/unit/test_pump_cadence.py
```
