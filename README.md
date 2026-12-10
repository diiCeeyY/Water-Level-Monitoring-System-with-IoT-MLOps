# Water Level Monitoring System with IoT and MLOps

An end-to-end industrial IoT water-level monitoring, forecasting, and operational automation platform. The system ingests high-frequency ultrasonic telemetry, detects anomalies with rule-based and machine-learning diagnostics, forecasts water levels up to 24 hours ahead, and serves real-time predictions via an automated MLOps pipeline.

---

## 🏗 Architecture Overview

```mermaid
flowchart LR
    subgraph IoT ["IoT & Edge"]
        ESP32["ESP32 / Wokwi Simulator"] -->|MQTT| Mosquitto["Mosquitto Broker"]
    end

    subgraph Ingestion ["Ingestion & Storage"]
        Mosquitto -->|MQTT Ingest| NodeRED["Node-RED Ingestion Flow"]
        NodeRED -->|Relational & Time-Series| TimescaleDB[("TimescaleDB (PostgreSQL)")]
    end

    subgraph MLOps ["ML & MLOps Pipeline"]
        TimescaleDB -.->|15-min Grid Resampling| DVC["DVC Pipeline (Data & Stages)"]
        DVC --> TrainForecast["Forecasting (Ridge / LightGBM)"]
        DVC --> TrainAnomaly["Anomaly Detection (IForest + Rules)"]
        TrainForecast & TrainAnomaly --> MLflow[("MLflow Tracking & Registry")]
        MLflow --> Gate["Automated Promotion Gate"]
    end

    subgraph Serving ["Serving & Application"]
        Gate -->|Champion Model Bundle| FastAPI["FastAPI Serving API"]
        FastAPI --> Endpoints["/v1/forecast\n/v1/anomaly\n/v1/models"]
    end
```

---

## 🚀 Key Implemented Features (Phases 1–6)

* **IoT Telemetry & Ingestion**:
  * JSON schema-validated distance and water level measurements.
  * Virtual tank geometry conversions (volume, percentage, height).
  * Node-RED flow routing valid telemetry to TimescaleDB and quarantining malformed messages.
* **Feature Engineering & Leakage Prevention**:
  * 15-minute right-edge grid resampling with median valid readings.
  * Lags, rolling window statistics, expected demand profiles (fit on training split only), and calendar features.
  * Comprehensive leakage and train/serving parity unit tests.
* **Machine Learning Models**:
  * **Forecasting (+6h & +24h)**: LightGBM and Ridge models strictly beating persistence and seasonal naive baselines.
  * **Anomaly Detection**: Multimodal Isolation Forest combined with a deterministic rule-based diagnostic engine (`LEAK`, `FROZEN_SENSOR`, `SPIKE`, `PUMP_RUNNING_DRY`).
  * **Autonomy Estimator**: Lead-time estimation (A1 current rate, A2 expected demand profile, A3 forecast crossing).
* **MLOps & Deployment**:
  * MLflow experiment tracking with nested hyperparameter search runs.
  * Automated development Promotion Gate checking candidate accuracy, relative champion improvement (≥ 5%), bias boundaries, and feature-hash compatibility.
  * High-performance FastAPI serving endpoints (`/v1/forecast`, `/v1/anomaly`, `/v1/models`, `/admin/reload`).
  * DVC pipeline tracking reproducible data generation, validation, and training stages.

**24-hour forecast status:** the 35% persistence-blend run is logged in MLflow
as exploratory only. Its blend weight was fixed after examining test results,
so its test bias is not independent promotion evidence. Do not promote this
candidate; choose any calibration using validation data only and evaluate it
on a fresh holdout period.

**Sealed evaluation status:** the earlier model-selection test split is
**development test (burned)**; replacement seed-`20261210` is the **sealed
holdout (used once)**.
Both horizons beat the best naive MAE and pass the low-level MAE comparison, but
normal-regime bias fails at both horizons and production alerts missed one of
two critical crossings. Overall acceptance is **FAIL**; false alarms were
0.47/week. See the [replacement report](reports/success/sealed_evaluation_replacement_20261210.json),
[original failed-attempt report](reports/success/sealed_evaluation.json), and
[frozen replacement policy](docs/SEALED_EVALUATION_REPLACEMENT.md).

---

## 🛠 Quick Start

### 1. Prerequisites & Virtual Environment

Requires **Python 3.11, 3.12, or 3.13** and Docker.

```bash
# Clone the repository
git clone https://github.com/diiCeeyY/Water-Level-Monitoring-System-with-IoT-MLOps.git
cd Water-Level-Monitoring-System-with-IoT-MLOps

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate      # On Linux/macOS
# .\.venv\Scripts\Activate.ps1 # On Windows PowerShell

# Install dependencies in editable mode
pip install --upgrade pip
pip install -e ".[dev,ml,api,data]"
```

### 2. Code Quality & Unit Tests

Run linting and the complete unit-test suite:

```bash
# Lint and format checks
ruff check .
ruff format --check src tests

# Run all unit tests
pytest -q
```

### 3. Success-Criteria Evidence

Generate `reports/success_criteria.md` from the saved model-evaluation reports
and recorded replay and MLflow/DVC evidence:

```bash
python -m wlm.validation.report
```

Missing end-to-end evidence is marked `NOT VERIFIED` rather than inferred from
implemented features. The MLflow/DVC snapshot in
`reports/success/07_mlops_versioning.json` is time-stamped; recapture it after
the MLflow registry or DVC pipeline changes.

### 4. Training & Model Registration

To run the forecasting and anomaly training pipelines with MLflow tracking:

```bash
# Start MLflow and TimescaleDB services via Docker
docker compose up -d timescaledb mlflow

# Train forecasting models and register challengers
python -m wlm.training.train_forecast --params params.yaml --horizon both --register

# Train and register the anomaly challenger
python -m wlm.training.train_anomaly --params params.yaml --register

# Evaluate early warning lead times
python -m wlm.training.evaluate_early_warning --params params.yaml

# Evaluate/promote only models that pass their gate
python -m wlm.training.gate --model wlm-forecast-6h --version challenger
python -m wlm.training.gate --model wlm-forecast-24h --version challenger
python -m wlm.training.gate --model wlm-anomaly-iforest --version challenger
```

### 5. Running the Serving API

Start the FastAPI inference application after all three champion aliases are
available. Override the container-only MLflow hostname when running on the host:
replace the `CHANGEME` placeholder in `.env` with a unique admin token before
using `/admin/reload`.

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
python -m uvicorn wlm.serving.app:app --host 127.0.0.1 --port 8000 --reload
```

* **API Documentation**: Visit [http://localhost:8000/docs](http://localhost:8000/docs) (or inspect [docs/openapi.json](docs/openapi.json)).
* **Healthcheck**: `curl http://localhost:8000/health`
* **Models Status**: `curl http://localhost:8000/v1/models`
* **Inference Endpoint**: `POST /v1/forecast` with `{"device_id": "tank-01"}`

---

## 📂 Project Structure

```text
├── config/              # Tank geometry (tank.yaml) and alert configurations
├── data/                # Raw and processed datasets (DVC-tracked)
├── docker-compose.yml   # Infrastructure orchestration (Mosquitto, Node-RED, TimescaleDB, Grafana, MLflow)
├── docs/                # Architecture roadmap, Docker guides, and OpenAPI schemas
├── dvc.yaml             # Reproducible DVC pipeline stages
├── infra/               # Service configurations (Mosquitto, Node-RED, TimescaleDB, MLflow)
├── iot/                 # Wokwi firmware sketch, diagram, and config
├── notebooks/           # Exploratory data analysis and feature walkthrough notebooks
├── params.yaml          # Pipeline hyperparameters and dataset split boundaries
├── pyproject.toml       # Build configuration, dependencies, and tool settings
├── reports/             # Metric evaluations, comparisons, and validation reports
├── schemas/             # JSON Schema data contracts
├── src/wlm/             # Core Python package
│   ├── data/            # Synthetic data generation and validation
│   ├── features/        # Shared grid resampling, forecasting & anomaly feature transforms
│   ├── models/          # Baselines, anomaly detectors, autonomy models, rules & bundles
│   ├── serving/         # FastAPI application, dependency injection, and model registry
│   └── training/        # Split, training, evaluation, and automated promotion gates
└── tests/               # Unit, integration, and contract test suites
```

---

## 📚 Documentation Links

* [Implementation Roadmap](docs/ROADMAP.md)
* [Comprehensive Project Guide](PROJECT_GUIDE.md)
* [Project command reference (Windows PowerShell)](docs/PROJECT_COMMANDS.md)
* [OpenAPI Specification](docs/openapi.json)
