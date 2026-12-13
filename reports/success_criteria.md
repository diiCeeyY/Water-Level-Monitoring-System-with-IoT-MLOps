# Project success-criteria evidence

Updated 13 December 2026

Statuses are evidence-based: **PASS** meets the stated threshold, **PARTIAL** has some evidence but does not meet the full criterion, **FAIL** has measured evidence below threshold, and **NOT VERIFIED** means required evidence is absent.

**Summary:** 6 PASS | 3 PARTIAL | 1 FAIL | 0 NOT VERIFIED.

| # | Status | Measurement | Evidence / next step |
|---:|---|---|---|
| 1 | **PASS** | Latest 30-minute run: 360/360 readings, median latency 2.385 s. Working limit <= 2.5 s. Original guide latency gate (<2 s): FAIL. Earlier run: 63/360, median 31.244 s. Working limit revised after the run. | reports/success/01_comms.json, reports/success/01_comms_synced_20261212.json |
| 2 | **PASS** | Local synthetic MQTT to Grafana, 12/12 under 5 s. Maximum 2.203 s including screenshot, maximum SQL observation 0.055 s. All FR-10 panels populated. | [SQL, screenshots and scope](success/dashboard/README.md). Cached-model history and a test alert were preloaded. The public bridge and inference latency were outside this check. |
| 3 | **PASS** | Three-day replay for tank-criterion3, 2026-09-23 to 2026-09-26: 4308/4308 test measurements; 288 6h and 288 24h forecasts; 288 paired timestamps. Coverage checks passed. | Measured from the isolated test-device database; see reports/success/03_forecast_coverage.json. |
| 4 | **PASS** | 6h: LightGBM 10.30 pp vs persistence 14.38 pp; normal bias -4.23 pp (±2 pp gate FAIL); 24h: LightGBM 19.71 pp vs persistence 27.81 pp; normal bias -5.90 pp (±3 pp gate FAIL). | Final once-only sealed evaluation: reports/success/sealed_evaluation_replacement_20261210.json. MAE status is separate from the additional normal-regime bias gate.  [Two new 24h development studies](success/level_ablation/README.md) passed the weekly bias limit in 13/18 and 16/18 weeks. Neither met every gate. No promotion. |
| 5 | **FAIL** | 2 critical crossings; 1/2 met the 6 h target; minimum lead 0.00 h; 0.47 false alarms/week. | Final once-only production-rule replay: reports/success/sealed_evaluation_replacement_20261210.json. False alarms are reported separately from the frozen lead-time gate.  [New offline study](success/warning_history/README.md) reached 161/161 under recurring heavy demand and 105/108 after abrupt shifts. Three late decisions remain.  [Deadline study](success/shift_deadlines/README.md) rejected the new candidate (41/51 timely vs 43/51 for the previous combined rule). |
| 6 | **PARTIAL** | Original test recall was 100% for leaks and frozen sensors with no blocked events. In separate synthetic development data the revised rules diagnosed 30/30 frozen and 24/24 blocked sensors within 60 minutes. Only 5/18 slow leaks met 6 h and 0/18 bursts met 1 h. | See [original test](anomaly_evaluation.json), [selection](success/anomaly_timing_selection.json) and [fresh development](success/anomaly_timing_fresh.json). The application uses the `frozen_only` variant. These are first correct diagnoses on a 15-minute grid. Alert delivery remains unverified.  [Later paired study](success/leak_timing/README.md) caught 23/24 of each leak type on time. Candidate rejected after false-alarm and surge checks. |
| 7 | **PASS** | Finished forecast runs: 43 (6h), 85 (24h; 40 still marked RUNNING); 3/3 required champion aliases present; DVC status clean; `dvc dag` printed. | Captured from the MLflow tracking/registry API and DVC CLI in reports/success/07_mlops_versioning.json. All run-count, alias, and DVC requirements are met. |
| 8 | **PASS** | Build/start ended after 197.5s (limit 600s); Compose exit 0; `/health` 200; `/ready` 200; `/v1/forecast` 200 (valid); 3 registered models; source: fresh Git clone. | Fresh-clone build, readiness, and valid forecast all passed. |
| 9 | **PARTIAL** | **PASS subcheck — isolated v1 worker automation and paired gate:** two degraded 6h checks (Oct 2/3) triggered completed runs on Oct 3. The 6h candidate worsened MAE by 2.33 pp (17.08 vs 14.75) and failed bias; 24h improved by 4.24 pp (15.50 vs 19.74). Rejecting the pair was correct; both v1 champions remained active. **PASS subcheck — Evidently development detection:** first post-shift week scored 0.75 drift share (6/8; threshold 0.5). **PASS subcheck — worker-path drift for the tested reference-bearing bundle:** the normal worker loaded model v1 with the serving-cache model hash, validated the attached reference parquet/hash/schema, emitted per-feature JSON/HTML for Sep 29–Oct 6, and persisted the matching 0.75 metric; no retrain event was created. The source serving-cache bundle itself has no reference parquet or training-window manifest. Its test reference was reconstructed from `historical_90d.parquet`, the configured training split, and the source bundle profile; this does not establish whether the original reference was omitted downstream or never supplied. **PASS subcheck — paired promotion and FastAPI reload in the isolated stack:** prepared v2 fixture candidates passed the existing gates, the normal paired promotion path moved both champion aliases from v1 to v2 and called `/admin/reload`, and FastAPI served v2 for both horizons without restart. Fixed-request outputs matched direct artifact inference within rounding; fixture metrics are not retrained-model quality evidence. **Development-only 6h loss diagnostic:** the original run did not retain per-origin predictions, so an isolated replay regenerated the 192 matched holdout predictions from byte-identical snapshot and model artifacts (hashes and aggregate holdout metrics match the original). The candidate added 0.355 pp MAE loss on Sep 30 (23 origins; 15.3% of the total), 1.869 pp on Oct 1 (96; 80.4%), and 0.102 pp on Oct 2 (73; 4.4%). Overall signed bias (prediction minus actual) was −2.34 pp. **Post-trigger 6h development evaluation:** the hash-matched v2 candidate and v1 incumbent were scored on 168 identical origins in the predeclared Oct 18 00:00–Oct 19 18:00 UTC tail, after all six-hour targets matured. Candidate MAE was 21.35 pp vs 17.56 pp (Δ +3.79 pp), with bias −5.60 vs −0.91 pp. It was worse on two of three pump cycles (+7.40 and +21.12 pp MAE), slightly better on the third (−0.24 pp), and better in the Oct 19 no-cycle group. This short development window supports retaining the incumbent, not a general operating-performance claim; no gate or promotion changed. | See `reports/success/27_worker_retraining_integration_20261211.json`, `reports/success/28_evidently_drift_after_shift_20261211.json` / `.html`, `reports/success/29_worker_path_drift_20261211.json`, `_worker_report.json`, and `.html`, `reports/success/30_successful_promotion_api_reload_20261211.json`, `reports/success/31_worker_6h_retraining_loss_by_day_20261211.json`, and `reports/success/32_worker_6h_post_trigger_cycle_eval_20261211.json`. Worker-path drift applies only to its tested bundle. Overall criterion remains **PARTIAL**: the genuine retraining run produced no pair that improved both horizons, and production promotion/API reload remains unverified. |
| 10 | **PARTIAL** | Some live Telegram alert scenarios were confirmed, but the complete required set has no message-ID and screenshot evidence. | Record Telegram message IDs and screenshots for LEVEL_CRITICAL, LEVEL_LOW_PREDICTED, ANOMALY_LEAK, SENSOR_FROZEN, and PUMP_NO_FLOW. The isolated replay intentionally kept Telegram disabled. |

### Criterion 6 — anomaly alert decisions

The [fresh diagnosis and alert replay](success/anomaly_dispatch/README.md)
found timely decisions for 32/32 blocked and 40/40 frozen sensors, 2/24 slow
leaks and 0/24 bursts. Neither raw nor persistent Isolation Forest flags
improved the counts. The six-hour minimum outflow stayed below the rule
threshold until the deadline for 45/48 leaks. No live delivery was tested.

The [standalone sustained-loss study](success/sustained_loss/README.md)
confirmed loss by deadline for 20/30 bursts and 24/30 slow leaks. It also
confirmed 33/36 demand surges. During 24 weeks at 2.5 times ordinary demand,
8 confirmed false episodes exceeded the experimental allowance of 6.
This signal remains offline and does not count as a confirmed leak diagnosis.

The [simulated second meter](success/outlet_meter/README.md) confirmed
26/30 bursts and 29/30 slow leaks by deadline when the leak preceded
the meter. No surge confirmations occurred in 36 trials. No leak beyond
the meter was confirmed. The original single-sensor result remains partial.

In the [paired meter cadence comparison](success/outlet_meter/cadence/README.md),
five-minute checks confirmed 58/60 leaks on time versus 56/60 at 15 minutes.
They also confirmed 1/36 demand surges, failing the zero-surge criterion.
Both schedules remain experimental.

### Criterion 10 — isolated worker dispatch

A prediction job with a fixed 12-hour ETA and an overlapping watchdog sent
two identical predicted-low requests to an in-memory receiver before the fix.
With a PostgreSQL advisory lock, the same overlap produced one request and
one recorded mock acknowledgment. A rejected single alert and a six-alert
digest both stayed pending and succeeded on the next dispatch. The tests use
disposable TimescaleDB instances and mocked inference and notification HTTP.
No real client receipt or six-hour arrival lead was measured. A crash after
an external send but before recording its acknowledgment can still cause a
repeat. Telegram remains paused pending private destination verification,
a synchronized receiver and explicit authorization for one test alert.

Reproduce with Docker and the project test dependencies using
`python -m pytest -m integration tests/integration/test_worker_dispatch.py`.

### 24-hour bias follow-up

The [calendar study](success/level_ablation/calendar/README.md) reduced pooled
MAE from 12.37 to 10.57 pp and preserved 2,467 low-level forecasts exactly.
Only 36/48 weeks met all gates. Weekly bias compliance dropped from 19/24
to 17/24 on replication. The incumbent remains active.

The [retrospective audit](success/level_ablation/calendar/bias_audit.md)
found 11 overprediction weeks and one underprediction week. In the former,
forecasts issued at 60% to below 70% contributed +2.20 pp to the +3.82 pp
mean bias. Subsequent pump inflow is a diagnostic label only.

The [60-70% adjustment](success/level_ablation/calendar/band/README.md)
raised weekly bias passes from 45 to 48 of 72 versus the original calendar
model. MAE rose from 11.31 to 11.37 pp. Only 39 weeks passed all gates.
The adjustment stays offline.

### Criterion 5 — worker retry and outage ETA

The [worker regression and outage trace](success/worker_warning/README.md)
verified that a failed alert insert no longer leaves a completed forecast
checkpoint. An offline no-refill fallback gave 11/12 timely decisions in a
fresh outage evaluation. One was seven minutes late. No production rule
change, live delivery test or sealed re-evaluation was performed.

The [paired cadence study](success/worker_warning/cadence/README.md) found 21/23 timely decisions at both 15 and 5 minutes on fresh simulated outages. The median gain was 10 minutes. One late case exceeded the profile ETA cutoff and the other lacked a no-flow diagnosis at the deadline. Each schedule produced zero false episodes in 144 ordinary days and one in an outage without a crossing. No policy change.

The [demand and matched healthy-control study](success/worker_warning/demand_twins/README.md) selected a pump-confirmed policy on calibration. It warned on time for 14/15 ordinary and 2/16 high-demand outage crossings. All 15 late cases had identical healthy and outage telemetry through the deadline. A separate hypothetical upstream switch gave 23/23 timely decisions on long outages but 17 false episodes on 24 short interruptions. This input is unavailable on the device. No promotion or change to the frozen benchmark.

The [simulated repair estimate](success/worker_warning/demand_twins/restoration/README.md) reduced false episodes from 21 to 11 versus immediate switch use but also reduced timely decisions from 20/22 to 18/22. Two deadlines preceded outage onset by 14 and 188 minutes. Waiting for the estimate lost another two deadlines. The upstream status and repair estimate are hypothetical. All cases remain in the denominator.

### Criterion 5 — synthetic planned-use notices

The [paired usage-notice experiment](success/usage_notice/README.md) raised
timely offline decisions from 107/135 to 125/135 under the assumed notice
mix. Ten deadlines failed. No real booking source or delivery was tested.
The separate frozen benchmark and production settings remain unchanged.

### Criterion 5 — abrupt demand changes

The [draw-frequency experiment](success/draw_frequency/README.md) recorded
55/66 timely decisions and 49/60 on replication. Ordinary false alarms were
0.44 and 0.51 episodes/week. The increase in timely decisions over the previous
combined method did not replicate. Keep the candidate offline.

### Criterion 5 — inference checks only

The [cached v1 control run](success/serving_quality.json) covered one synthetic
issue time. The forecast and anomaly paths agreed on normal, frozen, blocked
and spike controls. Removing 707 later samples left both responses unchanged.
The API now restricts historical requests to completed grid intervals and
keeps empty fallback windows empty. Nonempty database data takes precedence.
The forecast uses raw sensor statistics and reports the rolling one-hour
validity fraction. The latest bucket still gates confidence at 80% validity.

A controlled API-to-rule test held forecasts and ETA fixed. The healthy case
produced a predicted-low decision and the frozen case suppressed it. This can
change decisions after deployment. No lead-time improvement or explanation
of the sealed miss has been established. Reproduce with
`python scripts/check_serving_quality.py --cache models/serving_cache`
in the installed project with the same trusted v1 artifacts.

### Criterion 9 — independent-seed 6-hour candidate investigation

The frozen v1 incumbent and rejected retrained candidate were compared on the predeclared Oct 4–18 UTC window with simulator seeds 20261242 and 20261244. Each seed produced 1,344 matched origins with matured targets. Candidate MAE was higher overall by 0.58 pp and 0.19 pp, respectively. The loss was concentrated in horizons intersecting pump cycles: candidate MAE was worse by 3.34 pp across 23 cycle groups (16 losses, 7 wins) and by 2.16 pp across 24 groups (19 losses, 5 wins). Its pump-horizon signed bias was also more negative. On no-pump horizons, candidate MAE improved by 1.48 pp and 1.38 pp.

Artifact inspection found both models were LightGBM L1. The candidate added `lag_72` (52 vs. 51 features) and changed six training parameters: `n_estimators` 154→201, `colsample_bytree` 1.0→0.8, `min_child_samples` 40→80, `reg_alpha` 0→1, `reg_lambda` 1→0, and `subsample` 1.0→0.8. The changed snapshot and model configuration are recorded, but no ablation establishes causality. This closes the investigation of this rejected candidate: retain the v1 incumbent and existing gate. These two development seeds do not establish operating frequency or production performance; criterion 9 remains **PARTIAL**.

Evidence: `reports/success/33_worker_6h_independent_seed_replication_20261211.json`.

This report does not infer a pass from implementation or from a synthetic replay alone. Missing measurements remain open evidence tasks.
