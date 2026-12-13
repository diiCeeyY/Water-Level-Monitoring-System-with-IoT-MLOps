# Why the weekly 24-hour bias check failed

**Retain the incumbent.** Eleven weeks overpredicted and one underpredicted.
In the eleven, forecasts issued at 60% to below 70% accounted for 1,422 of
7,392 origins (19.2%) and +2.20 pp of the +3.82 pp average bias. In that
band, 441 forecasts with zero simulated pump inflow over the next 24 hours
averaged +38.83 pp error. The other 981 averaged -0.89 pp.

This split is retrospective. Which weeks failed and whether pumping followed
were both determined using future observations. The data do not show that
the model can distinguish these cases in advance. The band was identified
after inspecting both windows. The two periods below are descriptive.

| Issue level 60% to below 70% | July high | July pass | October high | October pass |
|---|---:|---:|---:|---:|
| Mean error (pp) | +14.05 | +2.90 | +9.32 | +1.25 |
| Any subsequent inflow | 61.6% | 84.7% | 75.0% | 87.9% |

Across all issue levels, mean 24-hour demand was 441.7 L in the high weeks,
453.1 L in passing weeks and 440.8 L in the low week. In that low week
(884007, week 2), pumped horizons contributed -5.81 pp and the others
+2.41 pp. The preceding week on the same seed overpredicted by 3.75 pp.
A fixed downward adjustment could worsen underprediction.

## All twelve failed weeks

Bias is forecast minus observed level in percentage points. Each contribution
is the sum of the group's errors divided by 672 weekly origins. The two flow
columns sum to guarded bias up to rounding. The last column overlaps them.

| Seed | Week | Unguarded | Guarded | No inflow | With inflow | 60-70% contribution |
|---|---:|---:|---:|---:|---:|---:|
| 883000 | 1 | +2.67 | +3.36 | +3.63 | -0.26 | +2.20 |
| 883000 | 2 | +4.00 | +4.70 | +6.20 | -1.50 | +3.69 |
| 883003 | 2 | +3.67 | +4.38 | +5.55 | -1.16 | +2.80 |
| 883004 | 2 | +3.66 | +3.88 | +3.36 | +0.52 | +1.84 |
| 883005 | 2 | +2.32 | +3.17 | +3.73 | -0.57 | +2.76 |
| 884000 | 2 | +2.86 | +3.21 | +2.19 | +1.02 | +0.01 |
| 884000 | 3 | +2.24 | +3.06 | +6.78 | -3.72 | +2.61 |
| 884001 | 3 | +4.10 | +3.28 | +1.56 | +1.71 | +0.57 |
| 884002 | 2 | +3.48 | +4.36 | +4.23 | +0.13 | +3.33 |
| 884003 | 1 | +4.12 | +4.85 | +4.27 | +0.58 | +1.48 |
| 884007 | 1 | +3.03 | +3.75 | +4.52 | -0.77 | +2.91 |
| 884007 | 2 | -3.44 | -3.40 | +2.41 | -5.81 | -0.57 |

The 60-70% band barely contributed on seed 884000 week 2. The low-level
guard changed four bias passes to failures and two failures to passes
(883004 week 3 and 884006 week 1). Eight failures remained with either
version. The guard also protected low-level accuracy in 13 weeks where
the unguarded model worsened it. The guard never changes a forecast at
60-70%, so it cannot explain that band's errors.

## Evidence and next test

The audit verified the original script, model, protocol and prediction
hashes, reconstructed event-free telemetry for all 16 seeds and matched
all 32,256 issue and target levels by timestamp. It reproduced the saved
weekly biases. A generator observation precedes that minute's flow. Physical
totals cover [issue, issue + 24 h), while target levels are 15-minute grid
medians. Positive inflow includes pumps already running at issue time.
Overlapping forecasts are dependent and counts do not represent pump cycles.

For a fresh development test, compare the frozen guarded forecast to a
conditional mean forecast limited to the identified band. The first hypothesis
is that absolute-error training favors the more common refill outcome there.
Keep the guard unchanged. Use only issue-time inputs, calibrate on separate
seeds, freeze before evaluation, and retain the same four weekly gates.
Report both bias directions and errors just outside the band. Neither the
hypothesis nor the historical sealed miss is resolved here.

Reproduce in the installed project with the matching cached v1 bundle.

```powershell
python scripts/audit_calendar_bias.py --prepare --cache "$env:TEMP/wlm-calendar-balance"
```

See the [full breakdown](bias_audit.json) and [original experiment](README.md).
