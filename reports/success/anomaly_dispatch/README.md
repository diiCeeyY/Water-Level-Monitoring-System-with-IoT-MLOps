# From anomaly diagnosis to alert decision

**Criterion 6 remains partial.** In this synthetic development replay, passing
the raw or persistent Isolation Forest flag into the diagnosis rules gave
the same timely counts as the existing API logic. No change is recommended.

| Event | Deadline | Timely first diagnoses | Timely new decisions | New decisions during event |
|---|---:|---:|---:|---:|
| Burst leak | 60 min | 0/24 | 0/24 | 0/24 |
| Slow leak | 6 h | 3/24 | 2/24 | 20/24 |
| Blocked sensor | 60 min | 32/32 | 32/32 | 32/32 |
| Frozen sensor | 60 min | 40/40 | 40/40 | 40/40 |

Each method started three leak alerts and zero blocked, frozen or unexpected
consumption alerts over 24 event-free control weeks. This comparison covers
ordinary controls only. It does not test sustained usage surges.

## Where detection failed

The cached v1 Isolation Forest flagged 24 of 37,632 scored grid points before
persistence and 16 after persistence. None fell between onset and deadline
during the corresponding event for any of the 120 injected faults. Feeding
the flag into the diagnostic function changed four grid diagnoses with raw
flags and three with persistence. Neither version improved timely counts.

Without a statistical flag, the leak rule requires a six-hour minimum outflow
of at least 2 L/h and night outflow of at least 1.5 L/h. In all 24 burst
events the largest observed six-hour minimum within the first hour was
zero. For 21 of 24 slow events the minimum never reached 2 L/h by the
deadline. Thus the minimum-flow condition alone ruled out timely diagnoses
for those 45 events. Alert confirmation cannot recover missing diagnoses.

A further experiment could test an independent short-window sustained-loss
signal against rapid draws and matched surges. The earlier [ambiguity study](../leak_timing/README.md)
found identical tank readings for matched demand and leaks. A generic
loss warning must be scored separately from a correct leak diagnosis.

## Scope and reproduction

January 2037 synthetic sequences used seeds 901000-901007 for events and
901008-901013 for controls. Each included three warmup days, 28 scored days
and one tail day. No threshold was fit or tuned. The service logic was
checked at 16 issue times on the first seed using at most eight days of
telemetry up to each issue time. All 16 diagnoses matched the replay.

The API reports a statistical flag separately from its rule diagnosis.
The other two comparisons pass the flag into the rules directly or after
two hits in three readings. The replay runs the project alert candidate,
rearm and transition functions on a continuous 15-minute grid. Unrelated
forecast inputs are fixed. Only new matching diagnoses or decisions inside
the event count, and leak confirmations require two votes since onset.
No network, database, live worker or Telegram delivery was tested.

Run in a separate checkout with the project, its API dependencies and the
cached v1 anomaly bundle. The command regenerates [the audit](audit.json).

```powershell
python scripts/audit_anomaly_dispatch.py --prepare --cache "$env:TEMP/wlm-anomaly-dispatch"
```
