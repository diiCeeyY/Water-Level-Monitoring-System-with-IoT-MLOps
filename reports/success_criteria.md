# Project success-criteria evidence

Generated: `2026-12-13T13:46:44+00:00`

Statuses are evidence-based: **PASS** meets the stated threshold, **PARTIAL** has some evidence but does not meet the full criterion, **FAIL** has measured evidence below threshold, and **NOT VERIFIED** means required evidence is absent.

**Summary:** 8 PASS | 1 PARTIAL | 1 FAIL | 0 NOT VERIFIED.

| # | Status | Measurement | Evidence / next step |
|---:|---|---|---|
| 1 | **PASS** | Latest 30-minute run received 358/360 readings with median latency 0.441 s. Required ≥95% delivery, continuous sequence and median <2 s. Earlier run received 357/360, median 7.079 s. | reports/success/01_comms.json, reports/success/01_comms_synced_20261212.json, reports/development/wokwi_baseline.json, reports/development/wokwi_30min.json |
| 2 | **PASS** | Local MQTT replay reached SQL in 0.105 s and all eleven panels in 2.478 s including screenshot. | reports/development/dashboard.json and reports/development/dashboard.png |
| 3 | **PASS** | Three-day replay for tank-criterion3, 2026-09-23 to 2026-09-26: 4308/4308 test measurements; 288 6h and 288 24h forecasts; 288 paired timestamps. Coverage checks passed. | Measured from the isolated test-device database; see reports/success/03_forecast_coverage.json. |
| 4 | **PASS** | 6h: LightGBM 10.30 pp vs persistence 14.38 pp; normal bias -4.23 pp (±2 pp gate FAIL); 24h: LightGBM 19.71 pp vs persistence 27.81 pp; normal bias -5.90 pp (±3 pp gate FAIL). | Final once-only sealed evaluation: reports/success/sealed_evaluation_replacement_20261210.json. MAE status is separate from the additional normal-regime bias gate. |
| 5 | **FAIL** | 2 critical crossings; 1/2 met the 6 h target; minimum lead 0.00 h; 0.47 false alarms/week. | Final once-only production-rule replay: reports/success/sealed_evaluation_replacement_20261210.json. The project scorecard also requires at most one false alarm per week. |
| 6 | **PASS** | Test event recall of 100% for leaks and 100% for frozen sensors, blocked recall 100%. 0.47 false alarms/week, 100% diagnosis accuracy. All required detection deadlines met. | Canonical test in reports/anomaly_evaluation.json. Additional development checks in reports/development/anomaly_seeds.json. |
| 7 | **PASS** | Finished forecast runs: 41 (6h), 82 (24h; 0 still marked RUNNING); 3/3 required champion aliases present; DVC status clean; `dvc dag` printed. | Captured from the MLflow tracking/registry API and DVC CLI in reports/development/versioning.json. All run-count, alias, and DVC requirements are met. |
| 8 | **PASS** | Build/start ended after 166.7s (limit 600s); Compose exit 0; `/health` 200; `/ready` 200; `/v1/forecast` 200 (valid); 3 registered models; source: fresh Git clone. | Fresh-clone build, readiness, and valid forecast measured in reports/development/clean_checkout.json. |
| 9 | **PASS** | Isolated sustained demand change triggered retraining with 75% input drift. Both challengers passed their gates and served via FastAPI. Persisted 48-hour MAE returned to 6h 13.42 pp (limit 14.24), 24h 14.32 pp (limit 22.42). | See [paired gate decisions](development/sustained_shift_gates.json) and [worker recovery metrics](development/post_promotion_worker.json). |
| 10 | **PARTIAL** | All five alert types were persisted by the API and worker during the isolated test. Receiving-client evidence is pending. | See reports/development/alert_path.json. Live verification requires Telegram message IDs, receiver timestamps, and screenshots. |

Each result applies to the run and conditions described in its evidence.
- [Twenty-issue review and phase Definitions of Done](development/README.md)
- [Earlier validation and experiments](success_criteria_notes.md)
