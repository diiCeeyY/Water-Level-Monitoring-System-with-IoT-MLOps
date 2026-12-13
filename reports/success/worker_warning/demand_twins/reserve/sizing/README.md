# Reserve sizing across the refill cycle

A 50% refill trigger reduced heavy-demand crossings within six hours from
6/36 to 2/36 and increased healthy heavy-demand starts from 129 to 173
(+34%). It removed six early crossings but introduced two at different
points in the refill cycle. Retain the existing 35% controller. These
simulations show a tradeoff and do not establish a six-hour guarantee.

In separate January 2049 development runs, the 95th percentile of six-hour
demand was 258 L under ordinary demand and 528 L under 2.5x demand.
There were six seeds and 3,456 overlapping windows per regime. Those
windows are not independent replicates. Nominal usable reserve above 15%
is 236 L at the 35% trigger and 412 L at 50%. These values describe the
trigger levels, not the measured reserve at a random outage onset.

The April evaluation used 12 fresh seeds per regime and three shared
onsets per seed, sampled from pump-off quarter hours in three bands of
the 35% trajectory (35-<50%, 50-<70%, and 70-<91%). The 50% trajectory
used the same clock times, demand and sensor noise. This design samples
different phases and does not estimate real outage frequency. Cases from
the same seed share a trajectory. During a hypothetical 24-hour supply
cut, cumulative withdrawal depletes each policy's true starting volume,
with zero inflow. A physical crossing at exactly six hours counts in
the first column. Alert decisions and notification delivery are outside
this reserve calculation.

| Demand | Trigger | Crossings by 6 h | Crossings by 24 h | Healthy starts | Healthy relay minutes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 35% | 0/36 | 11/36 | 48 | 822 |
| Ordinary | 50% | 0/36 | 6/36 | 66 | 819 |
| Heavy | 35% | 6/36 | 36/36 | 129 | 2244 |
| Heavy | 50% | 2/36 | 35/36 | 173 | 2202 |

Pump activity spans 72 healthy scoring days per regime and policy.
Healthy runtime is not a wear or electricity estimate. The earlier
fixed-threshold result of zero early heavy crossings at 50% did not
repeat. Here the remaining two came from the middle baseline band and
were avoided at 35%. Most heavy cuts still exhausted either reserve
within a day. The frozen warning benchmark remains 26/35.

Run the study and the verifier from the repo root with the installed
project dependencies.

```powershell
python scripts/study_reserve_sizing.py
python scripts/verify_reserve_sizing.py
```

See [the design and demand estimates](freeze.json) and [the matched outcomes](evaluation.json).
