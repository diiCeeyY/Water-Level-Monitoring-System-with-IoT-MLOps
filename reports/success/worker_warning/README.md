# Predicted-low warnings during outages

## Confirmed and fixed worker failure

The worker used the latest forecast and autonomy rows to decide whether a
15-minute slot was complete. It committed these rows before creating alerts.
With an injected PostgreSQL error at alert insertion, the original worker
left two forecasts, one anomaly score, three metrics and zero alerts.
The next poll processed zero slots, silently skipping a qualifying decision.

Commit 51dbdb3 shares a transaction between inference output storage,
alert history reads, and alert creation or resolution. A failed alert insert
now leaves all four counts at zero. With the same telemetry on retry, the
worker processes one slot, creates one pending LEVEL_LOW_PREDICTED alert and
does nothing on the third poll. Delivery remains outside the transaction.
This test uses TimescaleDB, fixture HTTP responses and disabled Telegram.
It does not retroactively recover lost alerts or change the existing
startup and 24-hour backlog limits. It cannot explain a historical sealed
miss without evidence of the same failure.

## Separate forecast limitation

Eight fresh synthetic 50-hour supply outages produced eight crossings.
Using the cached v1 models, both endpoint predictions stayed above the
15% critical level for all 1,347 issue times from 48 to 6 hours before
crossing. The interpolation therefore returned no ETA. The inference
service reproduced both predictions and the missing ETA at the last
eligible grid in all eight cases. None of those eight grids had low
confidence. Five runs first produced an ETA after the deadline, and
three produced none before crossing. See [the trace](outage_eta.json).

## Conditional fallback, offline only

When the point forecast has no ETA, require two consecutive pump-no-flow
diagnoses and a no-refill profile projection reaching critical within 24 h.
This is a conditional risk estimate. A pump alert alone receives no credit.
The rule uses the existing thresholds without fitting. The April 2042
calibration check and July evaluation use disjoint simulations with the
configured tank and ordinary controls.

| Development set | Point ETA timely | With conditional risk | Ordinary false episodes |
|---|---:|---:|---:|
| [April](calibration.json) | 0/4 | 3/4 | 0 in 24 days |
| [July](evaluation.json) | 0/12 | 11/12 | 0 in 72 days |

All timely conditional decisions followed outage onset. This comparison
uses the development risk matcher, its six-hour cooldown and 48-hour
matching window. It does not replay worker persistence, client receipt,
or abrupt heavy demand. The deployment rule remains unchanged.

For July seed 953001 the crossing was at 21:38 UTC. The first no-flow
diagnosis at 15:30 preceded the 15:38 deadline. The second at 15:45 came
seven minutes late. In April seed 952000 both final grids before the
deadline were normal and the no-refill ETA at the last grid was above
24 hours. The [service traces](late.json) support different reasons for
the two delays. Reducing confirmation alone would not address both.

## Reproduction

Use a separate checkout with the installed project, original cached v1
bundles and Docker. The scripts write development reports.

```powershell
python -m pytest -m integration tests/integration/test_worker_dispatch.py
python scripts/trace_outage_eta.py
python scripts/check_outage_fallback.py
python scripts/trace_late_fallback.py
```
