# Water Level Monitoring System with IoT and MLOps

Project for monitoring a simulated water tank. An ESP32 and ultrasonic sensor measure the level in Wokwi and control a simulated pump relay. The stack charts the level, volume, and estimated autonomy, forecasts the level at 6 h and 24 h, and detects anomalies. The MLOps pipeline versions data and models, monitors drift and forecast error, and can retrain and promote a pair of forecast models.

## Quick start for the demo

Use Git, Python 3.11–3.13, and Docker Desktop with Compose. Commands below use Windows PowerShell.

```powershell
git clone https://github.com/diiCeeyY/Water-Level-Monitoring-System-with-IoT-MLOps.git
Set-Location Water-Level-Monitoring-System-with-IoT-MLOps
python scripts/setup_local.py
$env:TELEGRAM_ENABLED = "false"
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
```

Setup creates local credentials on a fresh clone. On the first start, Compose seeds synthetic telemetry and prepares the initial forecast and anomaly models before starting FastAPI. The initial build and training can take several minutes.

| What to open | What to check |
| --- | --- |
| [Grafana](http://localhost:3000) | Open the water-level dashboard, select `tank-01`, and choose a time range containing the demo data. Sign in as `admin` with the generated `GRAFANA_ADMIN_PASSWORD` from your local `.env`. |
| [FastAPI](http://localhost:8000/docs) | Check `GET /ready` and `GET /v1/models`. Try `POST /v1/forecast` with `{"device_id":"tank-01"}` for the two forecast horizons. |
| [MLflow](http://localhost:5000) | Inspect training runs and the champion aliases. |

1. **Live sensor and relay.** Follow the Wokwi command sheet to configure the MQTT bridge and start the simulation. Change the distance from about 126 cm to 26 cm. Watch the level rise from roughly 26% to 93%, the relay switch off, and the new readings arrive in Grafana. [Wokwi commands](iot/wokwi/COMMANDS.md)
2. **MLOps dashboard.** Use the isolated historical replay to populate the rolling MAE charts. Choose the replay dates in Grafana. In **Served forecast model versions**, check the matched_48h column for each horizon. The default monitor needs 96 valid matches for the latest version in 48 hours. With one forecast every 15 minutes, the 24 h curve needs about two days from the first forecast. Loading historical readings alone does not create past forecasts. Select a range containing the replay measurements. [Isolated replay instructions](docs/PROJECT_COMMANDS.md#isolated-full-speed-replay)
3. **Alert check.** Use the alert dry run below to preview a message. The PowerShell guide also covers configuring a private test chat. [Alert commands](docs/PROJECT_COMMANDS.md#11-phase-8-alerts-and-telegram)

Use `docker compose down` to stop the demo and preserve its data volumes.

## Architecture

```mermaid
flowchart LR
    Wokwi["ESP32 and Wokwi<br/>HC-SR04 and relay"] -->|MQTT| Broker["Mosquitto"]
    Broker --> NodeRED["Node-RED<br/>validation and routing"]
    NodeRED --> DB[("TimescaleDB")]
    DB --> Grafana["Grafana<br/>level, volume, autonomy, MLOps"]
    DB --> Worker["Worker<br/>forecasts, anomalies and alert rules"]
    Worker <-->|Inference requests and results| API["FastAPI"]
    Worker -->|Results and alert decisions| DB
    Worker -->|If enabled| Telegram["Telegram"]
    History["Python<br/>labeled synthetic history"] --> DVC["DVC<br/>versioned data and pipeline"]
    DVC --> Train["Training<br/>LightGBM and Isolation Forest"]
    Train --> Registry["MLflow<br/>runs, models and aliases"]
    Registry -->|Champion models| API
    Worker --> Drift["Evidently<br/>input drift"]
    Drift -->|Drift metrics| DB
    Worker -->|Sustained forecast error| Retrain["Retraining and paired gates"]
    Retrain -->|On approved promotion| Registry
```

## Verified results and limits

| Check | Recorded result |
| --- | --- |
| Wokwi telemetry | 358 of 360 readings received in the 30-minute run. Median device-to-database latency was 0.441 s. |
| Forecasts on independent sealed seed `20261212` | At 6 h, MAE was **14.00 pp** vs **18.63 pp** for the best naive baseline. At 24 h, it was **22.39 pp** vs **29.92 pp**. Normal-regime 24 h bias was **−12.28 pp**, outside the ±3 pp limit. |
| Advance warnings | The active champions produced timely decisions for **108/108** crossings in three development stress scenarios. The independent sealed evaluation had **one missed crossing out of four**, so its six-hour criterion failed. |
| Retraining and reload | In an isolated sustained 5× demand-shift test, a genuinely retrained pair passed the gates, was promoted in MLflow, and was loaded by FastAPI. An earlier 2.5× shift produced a rejected pair. |
| Telegram | Twelve individual messages were received in a synthetic test. A six-hour lead measured from client receipt to an actual crossing in real time remains unverified. |

[Detailed validation results](reports/development/README.md) · [Independent sealed evaluation](reports/success/sealed_evaluation_independent_20261212.json)

## Generate data and run tests

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -e ".[dev,data,ml,api,jobs]"
& $py -m wlm.data.generate --params params.yaml --out data/raw
& $py -m pytest -q -m "not integration and not slow"
& $py -m wlm.alerts.telegram --test --dry-run
```

Data generation writes the readings and event labels under `data/raw/`. The final command previews a Telegram test message locally.

For manual model training, model registration, or retraining experiments, use the generated data and an isolated local registry. The demo uses Compose bootstrap. [Manual training and registration](docs/PROJECT_COMMANDS.md#7-train-forecasting-models-and-view-mlflow)

## Repository map

| Path | Contents |
| --- | --- |
| `iot/wokwi/` | Firmware and simulated wiring |
| `infra/` and `docker-compose.yml` | Broker, ingestion, storage, dashboards, and serving infrastructure |
| `src/wlm/` | Data generation, features, models, API, worker, monitoring, and alerts |
| `dvc.yaml` and `params.yaml` | Reproduction pipeline and experiment configuration |
| `tests/` and `.github/workflows/` | Test suite and GitHub Actions |
| `reports/` | Validation evidence and metrics |

[Full PowerShell command guide](docs/PROJECT_COMMANDS.md) · [OpenAPI schema](docs/openapi.json)
