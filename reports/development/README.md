# Water monitoring verification

The baseline was recorded on 13 December 2026. The 14 December follow-up covers development forecasts, anomaly detection, dashboard timing, and recorded Telegram delivery. The original thresholds are in [PROJECT_GUIDE.md](../../PROJECT_GUIDE.md). The release scorecard groups the same evidence by the ten project criteria. [Project scorecard](../success_criteria.md)

## 24h forecast bias follow-up on 26 December

**The new offline candidate passed the ±3 pp normal bias limit on the canonical development replay and 11 of 12 fresh simulations. Production still fails the canonical bias test.** [Per-seed forecasts and promotion checks](forecast_feedback.json)

| Development metric | Existing 24h model | Feedback candidate |
|---|---:|---:|
| Canonical normal bias, limit ±3 pp | −3.761 | −0.157 |
| Canonical pooled bias, limit ±2 pp | +1.202 | +5.644 |
| Canonical MAE in pp | 19.852 | 20.017 |
| Canonical MAE below 40% in pp | 17.659 | 26.105 |
| Normal bias passes on explored seeds | 10/31 | 31/31 |
| Normal bias passes on fresh seeds | 3/12 | 11/12 |
| Pooled bias passes across all seeds | 19/43 | 5/43 |

The candidate blends the transfer forecast with the issue-time level in equal proportions. Below pump start it uses the midpoint of the configured refill range as a neutral reference. At each quarter hour it compares the current observation to the uncorrected estimate issued 96 steps earlier. It uses 10% of the previous day's mean error after at least 24 observations at or above pump start. The final offset comes from separate normal validation rows. Training and evaluation use labels for identifying normal targets. Inference uses only available readings and forecasts.

The initial persistence blend passed 19/19 explored seeds and 10/12 follow-up seeds. Those 31 scenarios informed the feedback design. The new settings were then fixed before scoring the final 12 seeds (20271101–20271112). Seed 20271102 missed at −3.104 pp. The combined 42/43 result includes exploratory simulations.

The feedback model beat the naive MAE baseline overall and at low levels on all 43 seeds. Its canonical outage bias reached +23.618 pp. The existing numerical promotion checks passed on only 4/43 simulations. The canonical MAE exceeded the 18.8595 pp target for a 5% improvement, and pooled bias exceeded ±2 pp. The API and presentation use the registered model. The independent sealed evaluation remains the original record.

Reproduce with `.venv313/bin/python -m scripts.check_refill_transfer --out /tmp/forecast_feedback.json`. The reported sweep cached the same development generator frames before fitting and scoring to reuse them across experiments. The six focused tests in `tests/unit/test_refill_bias_followup.py` cover calibration, temporal ordering, physical limits and numerical gates.

## Presentation check on 26 December

From the project root on the presentation laptop, start the local stack and run the synthetic replay.

```bash
TELEGRAM_ENABLED=false ./scripts/rootless-compose up -d --wait
.venv313/bin/python -m scripts.presentation_demo
```

The replay uses the existing `tank-demo-replay` data. Both API responses refer to 13 December 2026 at 19:00 UTC. The measured grid level was 85.3%, the 6h forecast was 74.4%, the 24h forecast was 70.1% and the anomaly diagnosis was normal. The printed Grafana link shows the corresponding 48 hours. The dashboard displays the latest raw reading, while the API aggregates a 15-minute interval.

Run the live simulator in another terminal and open the [live Grafana dashboard](http://127.0.0.1:3000/d/wlm-main/water-level-monitoring?var-device=tank-01&from=now-15m&to=now). Sign in with the local Grafana credentials. Stop the simulator with Ctrl+C.

```bash
.venv-wlm/bin/python -m scripts.presentation_wokwi
```

The launcher uses Playwright and a temporary Wokwi browser session. It loads the local sketch, public configuration header and controller into the online simulator. The saved Wokwi project defaults to HiveMQ. The repository sketch, local inbound bridge and validator now use `test.mosquitto.org`. The script prints new Wokwi measurements read from TimescaleDB. The short SQL capture contained 21 consecutive readings (sequence 0–20), with a median ingestion delay of 0.181 s. During a separate 60-second subscription within that simulation, all 11 received messages passed schema and sequence checks. The recorded 30-minute result remains the duration test. A fresh browser check showed 51.5%, 606 L and 12 messages per minute. The live device still lacks eight days of recent readings, so the latest inference calls return HTTP 409. The time-window fix prevents a missing boundary sample from moving the requested issue time back an extra quarter.

### Forecast comparison and tests

The offline calibration now estimates the offset after protecting low-level forecasts and clipping predictions to tank limits. [Development results](forecast_guard_20261226.json) cover ten training simulations, the original 13 evaluation seeds and six new evaluation seeds. On the canonical simulation the new candidate reached −1.698 pp normal bias and 18.663 pp overall MAE, with +3.884 pp pooled bias. Normal bias met ±3 pp on 8/13 previous seeds and 6/6 additional seeds. The active model still has −3.761 pp canonical development bias. The candidate remains offline.

The full suite passed 399 tests with 13 warnings. The integration suite passed all nine tests. Ruff lint, format and Git whitespace checks passed. The forecast comparison reused freshly generated development feature frames. Reproduce it with the following commands.

```bash
.venv313/bin/python -m scripts.check_refill_transfer --out /tmp/forecast_guard_20261226.json
.venv313/bin/python -m pytest -q
DOCKER_HOST="unix://${XDG_RUNTIME_DIR}/wlm-docker/docker.sock" .venv313/bin/python -m pytest -q -m integration tests/integration
.venv313/bin/ruff check .
.venv313/bin/ruff format --check src tests scripts/{presentation_demo,presentation_wokwi,check_refill_transfer}.py
git diff --check
```

## Development recheck on 25 December 2026

The local worktree at `153710f` plus working changes was tested with Python 3.13. The [recheck evidence](recheck_20261225.json) contains the warning and anomaly replays, offline forecast comparisons, dashboard measurements, and registry audit.

| Items | Result |
|---|---|
| 1 · Six-hour warnings | **PASS with the deployed warning policy in replay.** 234/234 timely across seven synthetic stress seeds, minimum 7.20 h lead and maximum 0.4242 false warnings/week. The ordinary development replay passed 1/1 at 11.15 h with 0.9333/week. Suppressing warm-up alerts yielded **227/234**, with every miss before the first eligible issue. The serving code signalled risk by the six-hour deadline for all seven misses when warm-up was enabled. |
| 2 · Sealed warning | **FAIL in the existing independent evaluation**, with 3/4 crossings warned in time. |
| 3–5 · Forecasts | **24h bias remains a failure.** Canonical 24h bias −3.761 pp against ±3 pp. The prior ensemble again reached −2.455 pp, met the normal bias limit on 8/13 seeds and had +3.153 pp pooled bias on the canonical seed. The new offline correction using matured validation errors reached −3.138 pp and passed 0/8 deliberately selected challenging and fresh cases. No challenger qualified for promotion. Canonical 6h bias passed at −0.094 pp against ±2 pp. Refill-specific forecast limitations remain. |
| 6–8 · Anomalies | **PASS for false-alarm rate, leak and explicit dropout deadlines in the tested seeds.** Worst false-alarm rate 0.934/week across 28/28. All 28 slow leaks and 28 bursts were correctly diagnosed within 346 and 59 min respectively. The formerly late burst on 20270802 dropped from 61 to 31 min. All 28 dropouts were diagnosed, including the newly tested 22-minute dropout at 24 min. All frozen and blocked events were detected within 42 and 27 min. Overall detection remains **partial**, with 317/328 detected, including 103/104 spikes and 46/56 supply outages. |
| 9–13 · Registry and retraining | **PASS for the current registry checks.** Both forecast reference manifests verified, all three API versions matched their champion aliases (6h v1, 24h v2, anomaly v1), and zero forecast runs were marked RUNNING. The earlier isolated retraining and promotion evidence remains the basis for items 9 and 11. |
| 14 · Grafana latency | **PASS in a fresh isolated MQTT-to-browser test.** 12/12 under five seconds, median 1.863 s and maximum 2.318 s. Forecasts and alerts were fixture data. |
| 15–16 · Telegram | The prior recording covers simulated alert categories. Live receiver timing remains **unverified**. Local notifications were disabled during this retest. |
| 17–18 · Hosted CI and GHCR | The [main CI run](https://github.com/diiCeeyy/Water-Level-Monitoring-System-with-IoT-MLOps/actions/runs/49156821093) for `10842b3` succeeded. Both published `:main` manifests returned HTTP 200. Local working changes were tested locally. |
| 19 · Wokwi | Recorded 30-minute run passed at 358/360 readings and 0.441 s median. Its sketch hash matches the current checkout. The browser started the public project, but both MQTT subscription transports timed out during the fresh smoke attempt. |
| 20 · Physical pump | **Unverified** on physical hardware. |

The fast-drain rate grid now resolves estimates on both sides of the existing surge cutoff. The dropout rule checks whether a full 15-minute invalid interval ended during the most recent grid bucket. This catches outages that span buckets with no changes to the 15-minute confirmation requirement. One new seed counted an additional false sensor alarm, and its final rate still met the 1/week requirement. The remaining spike miss had no sample during the event. The ten missed supply outages all had zero pump-on samples and remained above the 35% start level.

All seven local Compose services were healthy after startup. After rebuilding the API, historical forecast and anomaly requests at 2026-12-12 13:30 UTC both returned HTTP 200. Live `tank-01` requests both returned HTTP 409 with insufficient history. The database held only 66 Wokwi readings, from 12–13 December, and the newest readings are separated from the bootstrap history by a gap. Genuine telemetry is required for live inference. DVC reports changed dependencies for development stages and a missing sealed cache.

### Verification commands

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WLM_REPLAY_WORKERS=6 .venv313/bin/python -m scripts.check_development --extra-seeds 20270308 20270309 20270310 20270821 > /tmp/warnings_20261225.json
.venv313/bin/python -m scripts.check_refill_transfer --out /tmp/forecast_20261225.json
.venv313/bin/python -m scripts.check_refill_bias --seeds 20261121 20270303 20270304 20270601 20270802 20270803 20270831 20270832 --out /tmp/primed_20261225.json
.venv313/bin/python -m scripts.check_anomaly_seeds --seeds 20261121 20261255 20261256 20261257 20270221 20270222 20270223 20270305 20270306 20270307 20270401 20270402 20270403 20270404 20270601 20270602 20270603 20270604 20270701 20270702 20270703 20270704 20270801 20270802 20270803 20270804 20270831 20270832 --out /tmp/anomaly_20261225.json
.venv313/bin/python -m scripts.audit_models
.venv313/bin/python -m pytest -q
DOCKER_HOST="unix://${XDG_RUNTIME_DIR}/wlm-docker/docker.sock" .venv313/bin/python -m pytest -q -m integration tests/integration
DOCKER_HOST="unix://${XDG_RUNTIME_DIR}/wlm-docker/docker.sock" PYTHONPATH=src .venv-wlm/bin/python scripts/check_dashboard_latency.py --output /tmp/dashboard_20261225
.venv313/bin/ruff check .
.venv313/bin/ruff format --check src tests scripts/check_{anomaly_seeds,development,refill_transfer,refill_bias}.py
git diff --check
```

The anomaly sweep used parallel scratch directories and the same generator, training call and audit as the sequential command above. The API warm-up check fed each generated stream to the serving window function at issue times through the six-hour deadline. Full tests passed 397/397 and the integration suite passed 9/9.

## Development follow-up on 14 December

These reruns cover items 1, 3, 7 and 8. The earlier table below retains its original seed sets and measurements. The registry, promotion criteria and sealed evaluations are unchanged.

| Check | Measured result |
|---|---|
| 1 · Six-hour warning | **PASS with warm-up alerts, FAIL without them.** In six heavy-demand runs the worker policy with recurring-risk warnings gave 204/204 timely crossings, minimum lead 7.20 h, maximum 0.4242 false warnings/week. The ordinary run gave 1/1 at 11.15 h and 0.9333/week. With all alerts suppressed until eight days of history, only 198/204 qualified. All six misses were July 8 UTC, before the first eligible issue on July 9 at 00:00 UTC. [Replay and missed crossings](warnings_followup.json) |
| 3 · 24h bias | **FAIL for incumbent and inconsistent offline candidate.** Canonical normal bias improved from −3.761 to −2.455 pp in the offline comparison. Overall MAE went from 19.852 to 18.664 pp and low-level MAE stayed at 17.659 pp. The ensemble met ±3 pp on 8/13 seeds versus 3/13 for the incumbent. The failures were 20270303 (−3.978), 20270304 (−3.116), 20270601 (−4.776), 20270802 (−4.306) and 20270803 (−4.352). Canonical outage bias rose to +20.531 pp and pooled bias to +3.153 pp. No promotion. [Offline comparison](refill_ensemble.json) |
| 7 · Detection | **PARTIAL.** Detected 295/305 events. All 26 slow leaks and 26 bursts met first-detection deadlines, maxima 346/360 and 59/60 min. The previous 374-minute case was already down to 314 min in the incoming tree and reproduced at 314 with both rate grids. On 20270802 a burst first triggered detection at 31 min and received its correct diagnosis at 61 min. The lowest per-seed diagnosis accuracy was 90.91%. Spikes were detected in 96/97 cases and outages in 43/52. [Rate comparison](drain_rate_followup.json) · [Event results](anomaly_retest_followup.json) |
| 8 · False alarms | **PASS on 26/26 seeds.** Worst 0.933982/week against ≤1. On 20270703 the three false leak episodes fell to one, plus one pump-no-flow episode, reducing the rate from 1.867964 to 0.933982. Every first-detection time on the original 22 seeds was unchanged. [Earlier replay](anomaly_retest.json) · [New replay](anomaly_retest_followup.json) |

The warning logic now checks for corroboration of historical lows before counting repeated troughs. It can warn after seven days of observations while both forecasts still require eight days. Suppressing every alert during that interval makes the six missed deadlines impossible. These are replay measurements, with no claim about live delivery or the cause of the sealed miss.

The offline ensemble averages the existing 24h estimate and the independent transfer model, then adds the mean normal validation residual from ten separate fitting seeds. It retains the incumbent below 40% or when the issue level is missing. Outage labels identify targets for supervised fitting, calibration and scoring only. No future pump states or outage labels enter issue-time features.

A weak recent estimate at one loss rate could reactivate older evidence at another rate. The filter now checks the same rate across adjacent estimates before using accumulated evidence. The post-scoring audit kept all misses in the denominators. The missed spike on 20270221 had zero transmitted samples during its minute. All nine missed outages had zero recorded pump-on samples and minimum valid levels above the 35% pump trigger. A transmission gap cannot identify a spike, and upstream availability is unobservable without an attempted refill or independent supply telemetry.

### Reproduce the development checks

The anomaly sweep ran in parallel scratch directories with one generated dataset and one `_train_anomaly` call per seed. The audit read those same generated rows after scoring. The offline forecast run reused freshly generated synthetic Parquet inputs. These commands regenerate the same inputs directly and write to temporary paths.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WLM_REPLAY_WORKERS=6 .venv313/bin/python -m scripts.check_development --extra-seeds 20270308 20270309 20270310 > /tmp/warnings_followup.json
.venv313/bin/python -m scripts.check_refill_transfer --out /tmp/refill_ensemble.json
.venv313/bin/python -m scripts.check_drain_rate_grid --out /tmp/drain_rate_followup.json
.venv313/bin/python -m scripts.check_anomaly_seeds --seeds 20261121 20261255 20261256 20261257 20270221 20270222 20270223 20270305 20270306 20270307 20270401 20270402 20270403 20270404 20270601 20270602 20270603 20270604 20270701 20270702 20270703 20270704 20270801 20270802 20270803 20270804 --out /tmp/anomaly_retest_followup.json
.venv313/bin/python -m pytest -q tests/unit/test_{anomaly_features,anomaly_rules,causal_warnings,refill_bias_followup}.py
.venv313/bin/python -m pytest -q
DOCKER_HOST="unix://${XDG_RUNTIME_DIR}/wlm-docker/docker.sock" .venv313/bin/python -m pytest -q -m integration tests/integration
.venv313/bin/ruff check .
.venv313/bin/ruff format --check src tests scripts/check_{anomaly_seeds,development,refill_transfer}.py
git diff --check
```

## Results for the 20 issues

| # | Check | Result |
|---:|---|---|
| 1 | Six-hour warnings | **PASS on the six tested heavy-demand replays.** All 203 crossings had at least six hours of lead with the development models and the existing 48-hour matching window. Disabling warm-up alerts yielded 197/203 timely crossings on those six seeds. The currently served champions passed all 108 crossings in the three established stress scenarios. [Active champion replay](active_warning.json) The ordinary development replay gave 11.15 h of lead and 0.933 false warnings per week. The isolated worker also created a recurrent-risk warning during warm-up, with no forecast rows before the required eight days of history. [Replay](replay.json) · [API and worker check](api_check.json) |
| 2 | Sealed warning | **FAIL.** The independent sealed run recorded a miss at 22:06 UTC on September 15. The saved report has the crossing and matching result, with insufficient issue-time evidence to determine the cause. The once-only evaluation remains the record of that run. [Independent sealed result](../success/sealed_evaluation_independent_20261212.json) · [Protocol](../../docs/SEALED_EVALUATION_INDEPENDENT_20261212.md) |
| 3 | 24-hour bias | **FAIL.** Canonical normal-regime 24h bias was −3.76 pp against ±3 pp. The new offline model passed 3/4 previous comparison seeds and 2/4 fresh seeds. Its canonical bias was −3.30 pp and low-level MAE rose from 17.66 to 27.37 pp. The candidate was rejected. [Transfer experiment](refill_transfer.json) · [Previous comparison](refill_bias_followup.json) |
| 4 | Six-hour bias | **PASS on the canonical development test.** Normal-regime bias was −0.09 pp against ±2 pp. The prior replacement sealed run failed this limit and the independent sealed run passed it. [Forecast metrics](../forecast_metrics.json) · [Replacement sealed result](../success/sealed_evaluation_replacement_20261210.json) |
| 5 | Forecasts around refills | **PARTIAL.** Both horizons beat persistence and seasonal naive on development rows with observed pump activity during the target window. Six-hour MAE was 18.26 pp with the pump and 8.32 pp without it. The corresponding biases were −8.56 pp and +3.44 pp. These slices use future pump activity to group evaluation rows. The forecaster uses only issue-time inputs. [Metrics by pump activity](refill_accuracy.json) |
| 6 | Blocked sensor | **PASS in the paired replays.** The revised 15-minute detector correctly diagnosed 20/20 events by 26 minutes, with zero false blockage episodes in eight control weeks. [Blocked sensor replay](blocked_windows.json) |
| 7 | Detection delays | **PARTIAL.** In 22 development simulations all 22 slow leaks and 22 bursts were diagnosed within 346 and 59 minutes respectively. The earlier 374-minute case took 314 minutes. The clipped spike on 20270306 was caught in 3 minutes. Across the suite 81/82 spikes were detected. The missing sample on 20270221 remains a miss. Seven supply-outage events also lacked a detection. [Delays and diagnoses](anomaly_retest.json) · [Missing sample](spike_trace.json) |
| 8 | False alarms | **PARTIAL.** 21/22 development seeds met the one-per-week limit. Seed 20270703 produced 1.868 per week, with three leak episodes and one pump-no-flow episode. The previous drain filter produced the same count on that seed. [Per-seed results](anomaly_retest.json) |
| 9 | Retrained model quality | **PASS in the sustained 5× demand scenario.** The genuine pair passed every promotion gate. Matched holdout MAE dropped from 19.84 to 13.54 pp at six hours and from 14.72 to 13.87 pp at 24 hours. The original 2.5× shift still produced a rejected pair. [Sustained shift gates](sustained_shift_gates.json) · [Original gate outcomes](retrain_gates.json) · [Earlier retries](retrain_timeline.json) |
| 10 | Drift reference data | **PASS for active bundles.** Both reference Parquet files match their manifest hashes, schemas, and row counts and have training-window metadata. The original cache discrepancy is unresolved. [Registry audit](active_registry.json) |
| 11 | Promotion and API reload | **PASS in the isolated stack with genuine retrained models.** MLflow moved both champion aliases to v12, and the already running API served both v12 forecasts after authenticated reload. The default registry continues serving 6h v1 and 24h v2. [API and alias evidence](isolated_registry_after_promotion.json) · [Forecast response](post_promotion.json) |
| 12 | MLflow housekeeping | **PASS now.** The current registry query found zero forecast runs marked RUNNING. The former 40-run state is historical and its cause is unresolved. [Registry audit](active_registry.json) |
| 13 | Model versions | **PASS now.** The API and champion aliases agree at 6h v1, 24h v2, anomaly v1. Pre-restart versions remain unexplained. [Registry audit](active_registry.json) |
| 14 | Grafana latency | **PASS.** On 14 December, all 12 isolated MQTT publishes rendered on the 11-panel dashboard within 5 seconds. Median 1.962 s, maximum 2.747 s. The fixture preloads forecasts and alerts. [Browser and SQL timing](dashboard_retest.json) · [Earlier worker/API run](dashboard.json) |
| 15 | Telegram receiver timing | **NOT VERIFIED.** Receiver timestamps and six hours of wall-clock lead still require a live receiving client. |
| 16 | Telegram alert types | **Confirmed for synthetic messages in Telegram Web.** In the project recording REC-PROJECT-WLM.mp4, the WLM bot chat shows device offline and sensor faults at 02:58, critical and predicted low at 03:02, and pump no-flow and leak alerts at 03:10. These are labeled simulation tests. The separate [worker replay](alert_path.json) checks SQL persistence. Live receipt lead time remains unverified. |
| 17 | Hosted CI | **PASS on main at 9fdf36b.** The later main commit `2b6aa1f` is a documentation cleanup marked `[skip ci]`. [Successful main run](https://github.com/diiCeeyY/Water-Level-Monitoring-System-with-IoT-MLOps/actions/runs/49126532799) |
| 18 | GHCR | **PASS.** Main CI published both images and verified both digests. A separate registry query returned HTTP 200 and an OCI digest for each `:main` manifest. [Workflow and registry evidence](main_release.json) |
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
| 5 · ML | Both MAEs beat naive. Canonical blocked sensor, leak recall and delay targets pass. Replays improve six-hour lead. Sealed warning coverage, 24-hour bias, one missing spike and a false-alarm overrun remain open. |
| 6 · MLOps registry | All three aliases match active serving versions. Both forecast models have verified reference data. At least six finished forecast runs per horizon, including trials. DVC reports the development pipeline clean. [Versioning](versioning.json) |
| 7 · Containers and worker | Fresh clone with local changes applied and empty volumes reached readiness and returned both forecast horizons in 166.7 seconds. A new fault-free three-day replay produced all 288 pairs, and the seven default services used about 909 MiB in a point-in-time check. [Clean deployment](clean_checkout.json) · [Three-day replay](forecast_coverage.json) |
| 8 · Alerts | Five alert types persisted from actual inference. The development warning target passed in data time. Telegram Web showed synthetic test messages. Wall-clock lead remains open. [Alert decisions](alert_path.json) |
| 9 · Drift and retraining | **PASS in the isolated sustained shift.** The policy triggered, Evidently reported 0.75 drift share, the real pair passed the original gates, and FastAPI loaded both v12 models. The worker persisted final 48-hour MAE of 13.42 pp at six hours and 14.32 pp at 24 hours. Both are within 1.2× the original reference. The six-hour replay was above the recovery limit on some earlier days. [Evidently](sustained_shift_drift/drift_20261017T000000Z.html) · [Worker metrics](post_promotion_worker.json) |
| 10 · Release and demo | Main CI, GHCR publication, and the local clean start are verified. Full acceptance and the final release tag remain open. |

## Follow-up checks

Live pump diagnosis now treats gaps according to the telemetry source. A
20-second gap interrupts confirmation at the Wokwi five-second cadence. The
same gap remains acceptable for one-minute replay. The ten-minute no-rise
requirement and two-attempt warning policy are unchanged.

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

## Live inference retest

Both latest-reading requests for `tank-01` return HTTP 409. TimescaleDB has
129,159 synthetic rows through 2026-12-12 13:45 UTC and 66 Wokwi readings
thereafter. The newer data do not form a usable inference window. With an
explicit `as_of` of `2026-12-12T13:45:00Z`, both API endpoints return HTTP 200.

For the demo, `tank-demo-replay` holds 12,921 timestamp-shifted synthetic
measurements in a separate device namespace. Both API endpoints return HTTP
200 for that device using the normal eight-day requirement. The seed operation
left the `tank-01` rows and registered champions unchanged. The worker skips
empty completed quarters so later quarters can proceed. It stores no
forecast or anomaly score for a missing quarter.

[Endpoint responses](inference_recovery.json)

The 104/108 warning result is the comparison with warm-up alerts
disabled. The replay with the existing data-derived warm-up alert passes
108/108 on the same three generated stress seeds. A cold start without enough
observations can still miss an early crossing. Both sealed evaluations remain
as recorded. The development DVC pipeline can be checked with
`dvc status dvc.yaml`. The full status still reports that the sealed output
is absent from the cache.

A fresh 60-second Wokwi smoke test verified the current firmware's public MQTT
messages on an isolated topic. The earlier [30-minute SQL latency capture](wokwi_30min.json)
covers the full bridge and database path. [Fresh MQTT smoke test](wokwi_fresh_smoke.json)

## 14 December development checks

The leak detector keeps the four-hour estimate and adds a continuous six-hour estimate for small losses. The burst detector checks for sustained pump-off flow across a refill or a large household draw. The sensor check requires a return to a plausible distance after a single saturated reading.

The first 18 simulations informed development. The four 202707xx simulations were run after the detector design was frozen. Seed 20270703 exceeded the false-alarm budget with both drain filters. The event report includes missed events and distinguishes first detection from correct diagnosis. The dashboard timing run used a disposable local stack and the local development bundles.

Run from the repository root in the Python environment with the project installed. The dashboard check also needs Docker, Playwright and its Chromium browser.

```bash
WLM_REPLAY_WORKERS=6 OMP_NUM_THREADS=1 python -m scripts.check_development --extra-seeds 20270211 20270212 20270213
python -m scripts.check_anomaly_seeds --seeds 20261121 20261255 20261256 20261257 20270221 20270222 20270223 20270305 20270306 20270307 20270401 20270402 20270403 20270404 20270601 20270602 20270603 20270604 20270701 20270702 20270703 20270704 --out /tmp/anomaly_retest.json
python -m scripts.check_refill_transfer --out /tmp/refill_transfer.json
python scripts/check_dashboard_latency.py --output /tmp/wlm-dashboard-retest
```
