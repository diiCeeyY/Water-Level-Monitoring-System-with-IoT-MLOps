# Why the adaptive schedule produced three additional crossings

The adaptive schedule left a smaller usable reserve when the supply failed
in all three runs where it crossed 15% and the 35% controller did not.
Each run was reproduced from the saved schedule. Crossing timestamps,
start counts and relay runtime matched the evaluation for all 24 traces.

| Seed | Last successful inflow before onset, 35% / adaptive | Usable reserve at onset, 35% / adaptive | Total outage demand |
| --- | ---: | ---: | ---: |
| 1011010 | 87 / 773 min | 910 / 270 L | 632 L |
| 1011013 | 108 / 882 min | 860 / 460 L | 708 L |
| 1011015 | 97 / 671 min | 740 / 380 L | 732 L |

The same per-minute demand and sensor noise were present under all three
policies within each outage. There was no inflow or leakage during these
outages. For every minute the recorded post-withdrawal volume equaled
onset volume minus cumulative demand, floored at zero. In the three
cases above the same demand exhausted the adaptive reserve and left the
35% reserve above critical. The sensor-based crossings agreed with the
physical crossing outcome. A higher or time-varying start threshold
can change the timing of the most recent fill and produce less reserve
at an arbitrary outage onset.

The sole adaptive crossing within six hours was seed 1011013, at 20:02
after a 14:40 UTC outage onset. The first six hours required 472 L.
The adaptive policy had 460 L above critical at onset. The fixed
35% and 50% policies had 860 and 660 L, respectively.

This is a retrospective audit of the eight original development outages.
It establishes the simulated mechanism for those cases. The audit leaves
the candidate rejected and does not validate a new policy or measure alert
lead time. The frozen warning benchmark remains 26/35.

Run `python scripts/diagnose_adaptive_reserve.py` to reproduce the
[minute-level balance checks and per-outage summary](diagnosis.json).
