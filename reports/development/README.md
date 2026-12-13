# Water monitoring verification

The results below apply to the local working tree tested on 13 December 2026. The original thresholds are in [PROJECT_GUIDE.md](../../PROJECT_GUIDE.md). The release scorecard groups the same evidence by the ten project criteria. [Project scorecard](../success_criteria.md)

## Results for the 20 issues

| # | Check | Result |
|---:|---|---|
| 1 | Six-hour warnings | **PASS on the six tested heavy-demand replays.** All 203 crossings had at least six hours of lead with the development models and the existing 48-hour matching window. The currently served champions passed all 108 crossings in the three established stress scenarios. [Active champion replay](active_warning.json) The ordinary development replay gave 11.15 h of lead and 0.933 false warnings per week. The isolated worker also created a recurrent-risk warning during warm-up, with no forecast rows before the required eight days of history. [Replay](replay.json) · [API and worker check](api_check.json) |
| 2 | Sealed warning | **FAIL.** The independent sealed run recorded a miss at 22:06 UTC on September 15. The saved report has the crossing and matching result, with insufficient issue-time evidence to determine the cause. The once-only evaluation remains the record of that run. [Independent sealed result](../success/sealed_evaluation_independent_20261212.json) · [Protocol](../../docs/SEALED_EVALUATION_INDEPENDENT_20261212.md) |
| 3 | 24-hour bias | **FAIL.** Normal-regime bias was −3.76 pp on the canonical development test, outside ±3 pp. A water-balance experiment also failed the limit there and had higher MAE. [Forecast metrics](../forecast_metrics.json) · [Water-balance comparison](hydraulic_24h.json) · [Causal bias correction](rolling_bias_24h.json) |
| 4 | Six-hour bias | **PASS on the canonical development test.** Normal-regime bias was −0.09 pp against ±2 pp. The prior replacement sealed run failed this limit and the independent sealed run passed it. [Forecast metrics](../forecast_metrics.json) · [Replacement sealed result](../success/sealed_evaluation_replacement_20261210.json) |
| 5 | Forecasts around refills | **PARTIAL.** Both horizons beat persistence and seasonal naive on development rows with observed pump activity during the target window. Six-hour MAE was 18.26 pp with the pump and 8.32 pp without it. The corresponding biases were −8.56 pp and +3.44 pp. These slices use future pump activity to group evaluation rows. The forecaster uses only issue-time inputs. [Metrics by pump activity](refill_accuracy.json) |
| 6 | Blocked sensor | **PASS in the paired replays.** The revised 15-minute detector correctly diagnosed 20/20 events by 26 minutes, with zero false blockage episodes in eight control weeks. [Blocked sensor replay](blocked_windows.json) |
| 7 | Detection delays | **PARTIAL across operating scenarios.** The canonical test met the required deadlines. In additional development tests one slow leak took 374 minutes against a 360-minute deadline, and one simulated spike was missed. The one anomalous sample was absent from the recorded stream. [Spike trace](spike_trace.json) · [Slow-leak trace](slow_leak_trace.json) Supply outages are scored separately as warning hazards. [Canonical anomaly report](../anomaly_evaluation.json) · [Six development seeds](anomaly_seeds.json) |
| 8 | False alarms | **PASS in the canonical test and six additional seeds.** Canonical rate was 0.467 per week. The worst additional seed had 0.934 per week against a limit of one. See item 7 for remaining detection misses. [Per-seed results](anomaly_seeds.json) |
| 9 | Retrained model quality | **PASS in the sustained 5× demand scenario.** The genuine pair passed every promotion gate. Matched holdout MAE dropped from 19.84 to 13.54 pp at six hours and from 14.72 to 13.87 pp at 24 hours. The original 2.5× shift still produced a rejected pair. [Sustained shift gates](sustained_shift_gates.json) · [Original gate outcomes](retrain_gates.json) · [Earlier retries](retrain_timeline.json) |
| 10 | Drift reference data | **PASS for active bundles.** Both reference Parquet files match their manifest hashes, schemas, and row counts and have training-window metadata. The original cache discrepancy is unresolved. [Registry audit](active_registry.json) |
| 11 | Promotion and API reload | **PASS in the isolated stack with genuine retrained models.** MLflow moved both champion aliases to v12, and the already running API served both v12 forecasts after authenticated reload. The default registry continues serving 6h v1 and 24h v2. [API and alias evidence](isolated_registry_after_promotion.json) · [Forecast response](post_promotion.json) |
| 12 | MLflow housekeeping | **PASS now.** The current registry query found zero forecast runs marked RUNNING. The former 40-run state is historical and its cause is unresolved. [Registry audit](active_registry.json) |
| 13 | Model versions | **PASS now.** The API and champion aliases agree at 6h v1, 24h v2, anomaly v1. Pre-restart versions remain unexplained. [Registry audit](active_registry.json) |
| 14 | Grafana latency | **PASS.** A local MQTT publication arrived in SQL in 0.105 s and all eleven panels rendered in 2.478 s including screenshot capture. The test exercised the worker and API. An independent 12-publish check also met the five-second target. [Full-stack timing](dashboard.json) · [Rendered dashboard](dashboard.png) · [Independent dashboard check](../success/dashboard/README.md) |
| 15 | Telegram receiver timing | **NOT VERIFIED.** Receiver timestamps and six hours of wall-clock lead still require a live receiving client. |
| 16 | Telegram alert types | **PARTIAL.** All five required types were created by the real API and worker and persisted to SQL. The Telegram transport was tested with an in-memory receiver and delivery to the configured chat was deferred. [Alert decisions](alert_path.json) |
| 17 | Hosted CI | **PASS for the branch at d92c8cf.** The most recent main run failed. Local changes were exercised by the Python matrix and integration suite. [Branch run](https://github.com/diiCeeyY/Water-Level-Monitoring-System-with-IoT-MLOps/actions/runs/49067148366) · [Main run](https://github.com/diiCeeyY/Water-Level-Monitoring-System-with-IoT-MLOps/actions/runs/47875127017) |
| 18 | GHCR | **NOT VERIFIED.** Local API and jobs images built successfully. The branch run builds images. GHCR publishing and digest verification run on pushes to main and require a successful authenticated publish. [CI and registry audit](hosted_ci.json) |
| 19 | Wokwi latency | **PASS.** The current firmware delivered 358/360 readings with continuous sequence numbers and a 0.441 s median over 30 minutes. The original limit is strictly below 2 s. [SQL measurements](wokwi_30min.json) · [Before and after](wokwi_latency.png) · [Simulator capture](wokwi_30min.png) |
| 20 | Physical pump | **OUTSIDE AND UNVERIFIED.** The project scope uses the Wokwi relay and LED. The firmware compiled for ESP32 and the relay, dry-run, retry and invalid-sensor contract test passed. A claim about actual hydraulic operation requires the pump and bench test. [Relay ON in Wokwi](simulated_relay_on.png) · [Firmware test](../../tests/contract/test_firmware.py) · [Simulation guide](../../iot/wokwi/README.md) |

## Phase Definitions of Done

| Phase | Evidence and open requirements |
|---|---|
| 0 · Environment and CI | Compose accepts the generated untracked environment file. The latest local matrix passed 380 unit and contract tests on each of Python 3.11, 3.12 and 3.13. The isolated integration suite passed all nine tests. A clean clone installed the dev extras and passed its test suite. The Linux machine uses a dedicated rootless Docker daemon. Apply the documented WSL2 memory limit on Windows. Hosted CI is green on the branch snapshot. Use Python 3.11 through 3.13 for a fresh install. The host default Python 3.14 falls outside the supported versions. |
| 1 · Data contract and ESP32 | The ESP32 firmware compiles, golden messages agree with ingestion validation, and live Wokwi telemetry produced 12 valid payloads in 60 seconds. The public simulator project contains the wiring and project code. [Firmware](../../iot/wokwi/README.md) · [Schema check](wokwi_schema.json) |
| 2 · Broker, ingestion and database | The local suite verifies broker authentication and roles. The public bridge probe reached SQL in 1.339 seconds, quarantined the malformed payload, ignored the other prefix, and stored one row from a duplicated publication. [Public probe](public_bridge.json) The [30-minute capture](wokwi_30min.json) passed the original delivery and latency thresholds. |
| 3 · Synthetic history and replay | Generated 129,172 measurements and 48 labels. Loader retried without duplicates. Stored all 1,436 messages in the prior accelerated one-day test. Verified water balance, refill timing and EDA plots. [Development data check](data_pipeline.json) · [Refill plot](../data_validation/refill_timing.png) |
| 4 · Grafana | Persisted Grafana configuration restored after container recreation. Eleven panels populated within the five-second limit. [Browser capture](dashboard.png) |
| 5 · ML | Both MAEs beat naive. Canonical blocked sensor, leak recall and delay targets pass. Replays improve six-hour lead. The sealed lead miss, 24-hour bias and some additional anomaly delays still fail. |
| 6 · MLOps registry | All three aliases match active serving versions. Both forecast models have verified reference data. At least six finished forecast runs per horizon, including trials. DVC reports the development pipeline clean. [Versioning](versioning.json) |
| 7 · Containers and worker | Fresh clone with local changes applied and empty volumes reached readiness and returned both forecast horizons in 166.7 seconds. A new fault-free three-day replay produced all 288 pairs, and the seven default services used about 909 MiB in a point-in-time check. [Clean deployment](clean_checkout.json) · [Three-day replay](forecast_coverage.json) |
| 8 · Alerts | Five alert types persisted from actual inference. The development warning target passed in data time. Receiver coverage and wall-clock lead remain open. [Alert decisions](alert_path.json) |
| 9 · Drift and retraining | **PASS in the isolated sustained shift.** The policy triggered, Evidently reported 0.75 drift share, the real pair passed the original gates, and FastAPI loaded both v12 models. The worker persisted final 48-hour MAE of 13.42 pp at six hours and 14.32 pp at 24 hours. Both are within 1.2× the original reference. The six-hour replay was above the recovery limit on some earlier days. [Evidently](sustained_shift_drift/drift_20261017T000000Z.html) · [Worker metrics](post_promotion_worker.json) |
| 10 · Release and demo | Hosted branch CI, local clean start and local images verified. Full acceptance, main CI, GHCR verification and the final release tag remain open. |

## Reproduce the local checks

Use a separate working copy for experiments that write to DVC, MLflow or
TimescaleDB. On the configured Linux machine, `./scripts/rootless-compose`
selects the project Docker daemon.

```bash
TELEGRAM_ENABLED=false ./scripts/rootless-compose up -d --wait
./scripts/rootless-compose ps
curl --fail http://127.0.0.1:8000/ready
ruff check .
ruff format --check src tests
python -m pytest -q
dvc status dvc.yaml
dvc dag dvc.yaml
python -m scripts.audit_models
python -m wlm.validation.report
```

Use the DVC development pipeline to regenerate the forecast, alert and anomaly
reports. To repeat the standalone Wokwi check, use the current firmware,
synchronize UTC and gather a full 30 minutes of database timestamps and
sequence numbers. The pass threshold is at least 95% delivery with a continuous
sequence and a median below two seconds. [Wokwi commands](../../iot/wokwi/COMMANDS.md)

[Earlier development notes from December 12](dec12_notes.md)
