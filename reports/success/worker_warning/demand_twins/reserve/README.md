# Fixed reserve sensitivity

Offline development comparison of four pump start thresholds. The stop
threshold stays at 90%. No controller or alert policy was deployed.

Each of 64 scenarios was simulated at 35%, 50%, 65% and 80%, yielding 256
trajectories. Six scored days follow seven warmup days, with two follow-up
days. January 2047 seeds 1001000-1001031 cover ordinary and 2.5x demand,
each with 16 healthy and 16 outage runs. Outages last a sampled 6-50 hours.
Per-scenario demand and sensor noise are asserted identical across
thresholds. Healthy and outage arms share seed labels but are not asserted
to share demand because event allocation consumes random draws.

| Start level | Ordinary outage crossings | Heavy outage crossings | Heavy crossings within 6 h of onset | Healthy ordinary starts | Healthy heavy starts |
| --- | ---: | ---: | ---: | ---: | ---: |
| 35% | 9 | 15 | 4 | 63 | 156 |
| 50% | 7 | 13 | 0 | 92 | 215 |
| 65% | 7 | 13 | 0 | 135 | 332 |
| 80% | 2 | 12 | 0 | 309 | 745 |

Starts are totals over 96 scoring days per group. At 50%, healthy heavy
starts increase 37.8%; runtime changes from 2729 to 2725 minutes. Under
heavy outages runtime increases from 7127 to 7682 minutes. Runtime counts
the relay-on interval, including failed pumping attempts. It does not
measure electricity or hardware wear. Larger reserves can increase
attempts during outages because the existing dry-run retry remains active.

Crossing counts refer only to the outage interval. The healthy-arm crossing
arrays in the JSON are empty by construction and must not be interpreted
as a tested absence of every possible crossing. The future analysis should
retain all crossings when evaluating whole-system behavior.

A 50% threshold prevented the four observed short post-onset deadlines,
but later critical crossings remained. This is a sensitivity study with
no calibration selection or independent evaluation. It does not validate
a demand-adaptive controller, a six-hour reserve guarantee, forecast quality,
warning decisions or delivery. Raising a threshold alters trajectories and
cannot replace the frozen warning denominator. The 26/35 benchmark stays
unchanged. No sealed evaluation was used.

Reproduce from a development checkout with project dependencies.

```powershell
python scripts/study_reserve.py
python scripts/verify_reserve.py
```

The verifier recomputes summaries and checks recorded crossing times,
pump starts, runtime and pumped-volume bounds. Detailed paired results
are in [results.json](results.json).
