# Water monitoring development checks · 2026-12-12

These results use generated data and local candidates. No champion was promoted. The historical scorecard and once-only evaluations remain unchanged. The anomaly rules were refined after observing development results, so use fresh data for acceptance.

## Latest local recheck

The current Python 3.13 environment uses the declared pandas 2.3.3 and NumPy 2.4.6 versions. The full local test suite passed 271 tests on Python 3.11, 3.12, and 3.13; Ruff and formatting checks passed. The separate MQTT-to-Node-RED-to-TimescaleDB stack test also passed after recreating the local Node-RED service from the current Compose configuration. The previously running container had been created before the tank-config mount was added, so restarting it alone did not apply that mount.

The current local Compose stack reports all seven long-running services healthy after rebuilding the worker and recreating Grafana to apply the current watchdog and healthcheck settings. API readiness reports loaded models and a reachable database; MLflow and Grafana health endpoints return OK; the worker heartbeat is current. The API serves the same versions as the MLflow champions (6h v1, 24h v2, anomaly v1). The live read-only audit found zero forecast runs currently marked `RUNNING`. Both forecast champion bundles now include training-window metadata and hashed reference features (5,332 rows for 6h and 5,260 for 24h). This verifies the active local MLflow bundles, not any older or separate cache copies.

The local model-quality test used by CI passed. The latest hosted CI result available during this recheck is still the failed Dec 7 run: tests could not collect because `scikit-learn` and `fastapi` were missing. The local workflow now installs the required extras, but these worktree changes have not been pushed and no newer hosted run has verified the fix. Consequently CI and GHCR publication remain unverified.

Forecast training selects calibration using validation-only normal-regime bias, pooled bias, overall MAE, and low-level MAE versus the naive baseline. It now fails closed instead of returning an unqualified raw model when no candidate passes. On a fresh generated seed (20261250), 6h passed validation checks (normal bias −1.92 pp; low-level MAE 31.85 vs 35.85 pp baseline), but its test low-level MAE was 31.61 vs 28.06 pp persistence. No 24h candidate passed: normal-regime validation bias was −6.03 pp against a ±3 pp limit. No candidate was promoted. The anomaly detector found all 11 test events on this seed, but produced 1.40 false alarms/week, above the 1/week target. See [fresh_seed_recheck.json](./fresh_seed_recheck.json); these generated-data results are development evidence, not proof of production reliability.

The latest anomaly changes count false alarms as actionable episodes, recognize a blocked-sensor recovery discontinuity, and avoid classifying a strong pump refill as consumption/leak. Focused regression tests pass. On three fresh generated seeds, event recall ranged from 91.7% to 100% and false alarms ranged from 0.00 to 1.40/week. Seed 20261256 exceeded the 1/week target; seed 20261257 missed one test event, including one supply outage. The anomaly criterion therefore remains **not passed** across fresh scenarios. Seed-level inputs and exact results are recorded in [anomaly_recovery_recheck.json](./anomaly_recovery_recheck.json). No sealed holdout was used.

The forecast response already includes a current-consumption autonomy estimate, but warning rules previously used only profile autonomy. A conservative supplemental `AUTONOMY_LOW` trigger now uses current-rate autonomy <=6 h when level is <=35%, and it does not rearm until both profile and current-rate estimates recover. It passed focused alert/replay tests. Across the historical development replay and three heavy-demand seeds, it did not increase alert counts or false alarms; it slightly advanced two stress-seed minimum leads (0.00→0.20 h and 0.47→0.72 h), but did not meet the 6 h lead requirement for every crossing. This is a guarded improvement, **not a pass**. See [current_rate_warning_recheck.json](./current_rate_warning_recheck.json). No sealed holdout was used.

A follow-up sweep raised the autonomy trigger to 12–48 h and allowed it at levels up to 90%. The wider triggers produced 8.40–9.80 historical false alarms/week (budget: 1/week) and still left one crossing in each fresh stress seed below the 6 h target. Tracing the misses found sharp demand starting only 1.95 h and 2.72 h before the critical crossings; six hours before, the causal diagnosis was normal and forecasts remained above critical. A guaranteed six-hour warning for unannounced demand spikes needs an earlier exogenous signal or a higher false-alarm tolerance. The configured conservative threshold was retained. See the `threshold_sweep` and `missed_crossing_trace` sections of [current_rate_warning_recheck.json](./current_rate_warning_recheck.json).

The routine `scripts.check_development` replay now includes both fresh stress seeds (20261258 and 20261259), in addition to the established seed 20261222. It reports their compact warning summaries, so a passing replay on the single established seed cannot hide the known late crossings.

## Reproduce locally

Run in a fresh working copy with Python 3.11, 3.12, or 3.13 and the project's declared development dependencies. Use a separate working copy because the training commands write local model and report files.

```bash
python -m pytest tests/unit tests/contract -q
ruff check .
ruff format --check src tests
python -m wlm.data.generate --params params.yaml --out data/raw
python -m wlm.training.train_forecast --no-mlflow --trials 20 --save-bundle
python -m scripts.check_development > /tmp/forecast_replay.json
python -m wlm.training.train_anomaly --no-mlflow --save-bundle
```

Compare the forecast output and reports/anomaly_evaluation.json with the two JSON files here. The earlier reproduction passed 257 tests with seven warnings; see the latest local recheck above for current test results. These commands require no sealed holdout or notification credentials.

## Findings by screenshot item

| Items | Development result and remaining check |
|---|---|
| 1–2 | One development crossing had 8.62 h lead. Heavy demand seed 20261222 produced 35/35 timely crossings using production rules with the 48 h lookup, 31 distinct first warnings and 113 total alerts. This differs from the earlier risk classifier. The same alert can count for multiple crossings. Review alert volume and repeat on fresh scenarios. No attribution for the historical September 15 miss. |
| 3–5, 9 | Forecast selection and promotion check normal-regime bias, pooled bias, and low-level MAE against a naive baseline. On fresh seed 20261250, 6h passed validation but had worse test low-level MAE than persistence (31.61 vs 28.06 pp). No 24h candidate passed its ±3 pp normal-bias constraint (−6.03 pp). Fail-closed selection prevents either failure from being treated as an eligible candidate. No candidate was promoted; repeat with fresh operational data and pump-cycle regimes. |
| 6–8 | A paired fresh-seed blocked-sensor test now detects 20/20 events, with median correct-diagnosis delay reduced from 36.5 to 21.5 minutes using a 15-minute raw-sensor window; both windows detected 19/20 within 60 minutes. Neither version produced a blocked diagnosis in four 14-day event-free controls (176 healthy high-level/idle grid intervals). The one >60-minute event remained constrained by pump activity, so this is not a full pass. More broadly, on fresh generated seed 20261250 the anomaly detector found all 11 test events but produced 1.40 false alarms/week, above the 1/week target; validation had zero false alarms/week. See [blocked_sensor_15m_recheck.json](./blocked_sensor_15m_recheck.json) and [fresh_seed_recheck.json](./fresh_seed_recheck.json). General anomaly false-alarm performance remains unresolved; outage diagnosis depends on pump demand. |
| 10–13 | The active local 6h v1 and 24h v2 champion bundles contain training-window metadata and hashed reference features (5,332 and 5,260 rows); the API's three served versions match their aliases, with zero forecast runs currently `RUNNING`. This does not resolve the historical pre-restart discrepancy or verify separate legacy caches. Promotion/API reload has only been demonstrated with fixtures; genuine candidate quality still fails to justify promotion. |
| 14 | Main dashboard refresh is 2 s. Correlate UTC publish, DB insert and first rendered update on all ten panels using a timestamped screen recording. Exercise alerts and inference panels with matching events. Check each delay against 5 s. |
| 15–16 | In an approved test chat, record receiver UTC time, message ID and screenshot for LEVEL_CRITICAL, LEVEL_LOW_PREDICTED, ANOMALY_LEAK, SENSOR_FROZEN and PUMP_NO_FLOW. Pair the predicted warning with the observed crossing. Require at least 6 h from receipt. Bot API acknowledgement alone cannot prove arrival. |
| 17–18 | After authorized publication to main, verify the exact commit in Actions, including MQTT integration and the two GHCR manifest digests in the build summary. A local test run cannot establish publication. |
| 19 | Firmware now timestamps to milliseconds. Recompile and repeat the synchronized 30 min Wokwi run with 360 expected readings, checking median latency against the original <2 s limit. Better precision alone does not reduce network delay. |
| 20 | Physical operation remains unverified. If required, use a supervised hardware test and record actual pump state and measured level change. |

## Live read-only checks

Run against the intended local stack. Set API_BASE_URL and MLFLOW_TRACKING_URI if different from the default localhost ports.

```bash
docker compose ps
python -m scripts.audit_models
```

The audit lists open forecast runs and compares the three served versions to registry aliases. Save the JSON with a timestamp for future restart investigations. Missing historical logs cannot be recovered from current aliases.
