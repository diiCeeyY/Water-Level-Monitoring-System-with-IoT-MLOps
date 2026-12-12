# Six-hour warning study

**Decision: keep the combined rule offline.** Repeated daily stress became easier to anticipate, but the rule still missed three deadlines after abrupt demand changes. These are simulated decisions. Client arrival times remain unknown. The original 26/35 benchmark and the sealed results are unchanged.

## Fresh April 2029 simulations

Each group includes six independent seeds, each with four scored weeks. The first two result columns use the existing 48-hour matching window and a minimum six-hour lead. The next two require distinct decisions within 6 to 24 hours before each crossing.

| Scenario | v2 timely | Combined timely | v2 distinct | Combined distinct | Combined false episodes/week |
|---|---:|---:|---:|---:|---:|
| Ordinary demand | No crossings | No crossings | n/a | n/a | 15/24 = 0.625 |
| 10x demand, 3 L/min pump | 113/161 | 161/161 | 44/161 | 141/161 | 0/24 |
| 7x demand, 3 L/min pump | 141/145 | 145/145 | 82/145 | 139/145 | 15/24 = 0.625 |
| Two 50-hour outages per seed | 11/11 | 11/11 | 11/11 | 11/11 | 9/24 = 0.375 |

Ordinary operation met the agreed average budget of one false episode/week for both paths. The heavy-demand result comes at a cost. Decisions rose from 123 to 292, of which 35 had no crossing in the following 24 hours. The protocol counts false episodes only outside the interval from 48 hours before to 12 hours after a crossing, grouping false decisions within six hours. Frequent crossings can mask excess notifications. The heavy group still achieves 161 distinct matches at 6 to 48 hours, but just 73 at 6 to 12 hours. This study cannot establish precise ETA accuracy.

## Abrupt shift sensitivity check

Four additional independent July scenarios changed from ordinary to tenfold demand after nine days with the same 3 L/min pump. Under the 48-hour rule v2 reached 80/108 and the combined path reached 105/108. The three late leads were 0.82, 0.37 and 0.60 hours. On two seeds the first credited decision predated the switch. On the other two the first warning came late. None of the four initial crossings demonstrates a timely response to the change. Distinct 6 to 24-hour matches improved from 38 to 91.

## Design and interpretation

The nine previously diagnosed deadline failures all showed a positive three-hour level change at the deadline. This motivated a separate recurrence signal. The candidate retains v2's model and threshold, sensor checks, six-hour cooldown and two-grid reset. It adds an OR condition when pump duty over 24 hours reaches 50% and at least two of the last seven days had a crossing in the analogous 6 to 12-hour window. Even the most recent window ends 12 hours before issue. No future observation enters this trigger. The batch crossing finder uses observed valid levels and the existing six-hour recovery rule. The combined rule has no calibrated probability or precise arrival time.

January calibration used four runs per scenario. The search compared 12 choices before freezing the selected one and evaluating April. Each 39-day run includes seven warmup days, two days of warning history, 28 scored days and two days of follow-up. Crossing counts exclude warmup, history and follow-up. The pair shares the current development feature code, including recent sensor checks. The original model artifact is hash checked. This is a new comparison with its own windows, separate from the old benchmark.

## Evidence

See [protocol](protocol.json), [calibration](calibrate.json), [evaluation](evaluate.json), [abrupt demand shift](shift.json) and [independent matching audit](audit.json). Reproduce from the repository root with the installed project, the local v1 anomaly profile and the frozen v2 artifact. Use a separate checkout when regenerating evidence.

```powershell
python scripts/study_warning_history.py calibrate --cache "$env:TEMP/wlm-history"
python scripts/study_warning_history.py evaluate --cache "$env:TEMP/wlm-history"
python scripts/check_warning_shift.py
python scripts/verify_warning_history.py
```
