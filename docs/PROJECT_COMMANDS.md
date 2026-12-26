# Project command reference (Phases 0–10)

Windows PowerShell command sheet for the implemented project so far. Run commands
from the repository root unless stated otherwise. Values in angle brackets are
placeholders: replace them with your own non-secret values.

The [validation index](../reports/development/README.md) records the checks for
each revision. Keep local credentials out of screenshots and Git.

## 1. Python environment and tests

Create a virtual environment once, then activate it:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,data,ml,api,jobs]"
```

Check the selected tools:

```powershell
python --version
docker --version
docker compose version
```

Run all unit tests and code checks:

```powershell
python -m pytest -q
python -m ruff check .
python -m ruff format --check src tests
```

Run the Phase 1 tests only:

```powershell
python -m pytest tests\unit\test_tank_conversion.py tests\unit\test_schema.py tests\unit\test_firmware_config.py tests\unit\test_stream_validation.py -q
```

Validate the Wokwi diagram and telemetry JSON schema:

```powershell
Get-Content iot\wokwi\diagram.json -Raw | ConvertFrom-Json | Out-Null
Get-Content schemas\measurement.v1.schema.json -Raw | ConvertFrom-Json | Out-Null
```

## 2. Local URLs and ports

| Service | Address | Notes |
|---|---|---|
| Node-RED | <http://localhost:1880> | Ingestion flow editor |
| Grafana | <http://localhost:3000> | Sign in as `admin`; password is the local `GRAFANA_ADMIN_PASSWORD` in `.env` |
| MLflow | <http://localhost:5000> | Experiment runs, metrics, artifacts, and model registry |
| MLflow health | <http://localhost:5000/health> | Expected HTTP 200 when healthy |
| FastAPI docs | <http://localhost:8000/docs> | Available when the API is started |
| FastAPI health | <http://localhost:8000/health> | Process liveness endpoint |
| FastAPI readiness | <http://localhost:8000/ready> | Requires model bundles to have loaded |
| TimescaleDB | `127.0.0.1:5433` | PostgreSQL protocol, not a browser page; host port is configurable |
| MQTT / Mosquitto | `127.0.0.1:1883` | Local MQTT broker |

Within the Docker Compose network, applications connect to TimescaleDB at
`timescaledb:5432` and MLflow at `mlflow:5000`. A Python command run from Windows
uses `http://127.0.0.1:5000` for MLflow; the Docker-only hostname `mlflow` will
not resolve from the host.

## 3. Environment and Docker Compose

From Bash on Linux, initialize credentials before starting Compose:

```bash
python scripts/setup_local.py --env-only
python scripts/setup_local.py
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
```

The setup command preserves existing credentials. On the project machine
with the dedicated rootless Docker daemon, run `./scripts/rootless-compose ps`
to start the daemon and inspect the stack. Point the setup command at that
daemon with `DOCKER_HOST="unix://$XDG_RUNTIME_DIR/wlm-docker/docker.sock"`
and use `./scripts/rootless-compose` for the Compose commands above.
`TELEGRAM_ENABLED=false ./scripts/rootless-compose up -d --wait` keeps
notification dispatch disabled for a local demo.

Create `.env` from the example only if it does not exist. Edit local passwords
and settings in `.env`; do not put their values in this file:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

For the full IoT and dashboard stack, Docker Desktop must be running. If needed,
prepare the Mosquitto password file and render the broker bridge config:

```powershell
.\scripts\make-passwd.ps1
.\scripts\render-bridge.ps1
```

Validate the Compose configuration, build, and start all default services:

```powershell
docker compose config --quiet
docker compose up -d --build
docker compose ps
docker compose logs --tail 50 timescaledb mosquitto nodered grafana mlflow
docker stats --no-stream
```

On a brand-new deployment, Compose runs a one-shot bootstrap before starting
the API. It seeds synthetic telemetry and trains, registers, and gates the
initial forecast and anomaly champions. Existing deployments with telemetry
and all three champions are left unchanged. If a previous bootstrap was
interrupted, it resumes; an unmarked partial database or registry fails
explicitly rather than mixing seed data with existing state. The anomaly
bootstrap uses the untouched test partition for its one-time release gate,
because its threshold is calibrated on validation data.

Start only the database and MLflow for local model training:

```powershell
docker compose up -d timescaledb mlflow
docker compose ps timescaledb mlflow
Invoke-WebRequest http://localhost:5000/health -UseBasicParsing
Start-Process http://localhost:5000
```

Stop containers while preserving their named volumes:

```powershell
docker compose down
```

Do not add `-v` unless you deliberately want to delete persistent database,
Grafana, broker, and MLflow artifact data.

## 4. Wokwi firmware and live telemetry

Generate a unique public topic prefix, then copy the printed value into `.env`
as `MQTT_TOPIC_PREFIX`. A topic prefix is public, not a password:

```powershell
.\scripts\new-prefix.ps1 -Group <your-group>
```

Generate the firmware configuration from the project settings:

```powershell
python tools\gen_firmware_config.py
Get-Content iot\wokwi\config.h
```

Start the Wokwi simulation with its Play button; there is no repository CLI
command that launches the simulator. Keep the simulation running during a
telemetry test. The firmware publishes to `test.mosquitto.org`, so specify that
broker when using the validator (its default broker is different).

PowerShell does not automatically load `.env`. Set the prefix for this terminal
or replace the placeholder directly:

```powershell
$env:MQTT_TOPIC_PREFIX = "wlm/<your-group-prefix>"
python tools\validate_stream.py --prefix $env:MQTT_TOPIC_PREFIX --host test.mosquitto.org --seconds 60
```

Exit code `0` means messages arrived and passed validation; `1` means a message
was invalid; `2` means no message arrived or the broker could not be reached.

## 5. Historical dataset, DVC, and replay

Generate the deterministic historical data and event labels:

```powershell
python -m wlm.data.generate --params params.yaml --out data/raw
```

Validate the data and create validation plots:

```powershell
python -m wlm.data.validate --data data/raw/historical_90d.parquet --events data/raw/events_90d.parquet --params params.yaml --plots-dir reports/data_validation
```

Run/check the DVC pipeline:

```powershell
python -m pip install -e ".[data]"
python -m dvc repro
python -m dvc status
python -m dvc metrics show
```

If a DVC remote is configured, `python -m dvc push` sends files to that DVC
remote; it does not upload data to GitHub. In this workspace the configured
remote is a local filesystem path, so other computers cannot fetch from it
unless a shared remote is configured. The generated Parquet files are ignored
by Git and can be recreated with `dvc repro`.

Load the generated files into TimescaleDB through the Compose tools profile:

```powershell
docker compose --profile tools run --rm loader --data /app/data/raw/historical_90d.parquet --events /app/data/raw/events_90d.parquet
```

Replay one day of historical data at 720x speed (about two minutes):

```powershell
docker compose --profile tools run --rm replay --file /app/data/raw/historical_90d.parquet --from 2026-08-10 --days 1 --speed 720
```

### Isolated full-speed replay

The shared Node-RED ingress retains its 24-hour future-timestamp limit. For a multi-week accelerated run, use `docker-compose.replay.yml`: it creates a separate `wlm-replay` project, enables a 576-hour allowance only in that project's Node-RED, disables Telegram dispatch, and uses alternate host ports. Do not relax the normal stack's guard. Use fresh replay volumes and select the replay dates in Grafana at http://127.0.0.1:13000.

Use the disposable local demonstration stack with the historical dataset generated above. Stop that stack before copying its `wlm_pgdata`, `wlm_mlflow-artifacts`, and `wlm_nodered-data` volumes into the corresponding `wlm-replay_*` volumes. The database and MLflow artifacts must be copied together; the Node-RED volume carries encrypted flow credentials, while the overlay bind-mounts the current repository flow file. Keep the same `NODERED_CREDENTIAL_SECRET` from `.env`; do not display or copy `.env` into the repository.

```powershell
$env:POSTGRES_HOST_PORT = '5544'
$env:MQTT_HOST_PORT = '1884'
$env:NODERED_HOST_PORT = '1881'
$env:MLFLOW_HOST_PORT = '15000'
$env:API_HOST_PORT = '18000'
$env:GRAFANA_HOST_PORT = '13000'

docker compose stop

docker volume create wlm-replay_pgdata
docker volume create wlm-replay_mlflow-artifacts
docker volume create wlm-replay_nodered-data
docker run --rm --user 0:0 --entrypoint /bin/sh -v wlm_pgdata:/source:ro -v wlm-replay_pgdata:/target timescale/timescaledb:2.17.2-pg17 -c 'cp -a /source/. /target/'
docker run --rm --user 0:0 --entrypoint /bin/sh -v wlm_mlflow-artifacts:/source:ro -v wlm-replay_mlflow-artifacts:/target timescale/timescaledb:2.17.2-pg17 -c 'cp -a /source/. /target/'
docker run --rm --user 0:0 --entrypoint /bin/sh -v wlm_nodered-data:/source:ro -v wlm-replay_nodered-data:/target timescale/timescaledb:2.17.2-pg17 -c 'cp -a /source/. /target/'

docker compose -f docker-compose.yml -f docker-compose.replay.yml up -d timescaledb mosquitto nodered mlflow
docker compose -f docker-compose.yml -f docker-compose.replay.yml up -d api worker grafana
docker compose -f docker-compose.yml -f docker-compose.replay.yml --profile tools run --rm replay --file /app/data/raw/historical_90d.parquet --from 2026-09-07 --days 21 --speed 1440
```

The isolated registry may need a reference-bearing model bundle if its champion predates `reference_features.parquet`; any fixture alias setup belongs only in the cloned MLflow database. The isolated run intentionally suppresses Telegram delivery and does not enable automatic promotion or API reload.

## 6. TimescaleDB checks

Run SQL inside the database container. This uses the database username and
database name from the container environment without printing passwords:

```powershell
docker compose exec -T timescaledb sh -lc 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT current_database(), version();"'
docker compose exec -T timescaledb sh -lc 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT source, count(*), max(time) FROM measurements GROUP BY source ORDER BY source;"'
docker compose exec -T timescaledb sh -lc 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT device_id, online, last_seen, last_seq FROM device_status;"'
```

Compare device event time (`time`) with database receipt time (`ingested_at`)
for recent messages. The `source` column identifies Wokwi, replay, and synthetic rows:

```powershell
docker compose exec -T timescaledb sh -lc 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT source, time, seq, ingested_at, ROUND(EXTRACT(EPOCH FROM (ingested_at - time))::numeric, 2) AS delay_seconds FROM measurements ORDER BY ingested_at DESC LIMIT 20;"'
```

### Apply the MLflow database setup to an existing database volume

Init scripts run automatically only when PostgreSQL initializes a new volume.
If the existing database has no `mlflow` database yet, run the idempotent
Phase 6 setup script once:

```powershell
docker compose exec -T timescaledb sh -lc 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d postgres -f /docker-entrypoint-initdb.d/005_mlflow_db.sql'
```

The script uses `MLFLOW_DB_PASSWORD` from the container environment. Do not put
the password directly in the command.

## 7. Train forecasting models and view MLflow

Start MLflow and TimescaleDB, then open the MLflow UI:

```powershell
docker compose up -d timescaledb mlflow
Start-Process http://localhost:5000
```

Set UTF-8 output for Windows terminals. For a quick smoke test, train both
forecast horizons with two LightGBM search trials each:

```powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe -m wlm.training.train_forecast --params params.yaml --horizon both --trials 2 --mlflow-uri http://127.0.0.1:5000
```

For a longer run, increase the search trials. `--register` saves each forecast
bundle and registers it in MLflow with the `challenger` alias:

```powershell
.\.venv\Scripts\python.exe -m wlm.training.train_forecast --params params.yaml --horizon both --trials 5 --mlflow-uri http://127.0.0.1:5000
.\.venv\Scripts\python.exe -m wlm.training.train_forecast --params params.yaml --horizon both --trials 5 --register --mlflow-uri http://127.0.0.1:5000
```

Open the `wlm-forecast` experiment in MLflow to compare metrics, parameters,
tags, and artifacts. The host command uses `127.0.0.1`; `.env` may contain
`http://mlflow:5000`, which is intended for containers on the Compose network.

Train, evaluate, save, and register the anomaly detector:

```powershell
.\.venv\Scripts\python.exe -m wlm.training.train_anomaly --params params.yaml --register --mlflow-uri http://127.0.0.1:5000
```

This writes `reports/anomaly_evaluation.json`, logs validation/test event metrics
and report artifacts to the `wlm-anomaly` experiment, and registers a challenger.

Run the offline early-warning evaluation:

```powershell
.\.venv\Scripts\python.exe -m wlm.training.evaluate_early_warning --params params.yaml
```

Evaluate the registered challengers and promote only those that pass their
validation gates:

```powershell
.\.venv\Scripts\python.exe -m wlm.training.gate --model wlm-forecast-6h --version challenger --mlflow-uri http://127.0.0.1:5000
.\.venv\Scripts\python.exe -m wlm.training.gate --model wlm-forecast-24h --version challenger --mlflow-uri http://127.0.0.1:5000
.\.venv\Scripts\python.exe -m wlm.training.gate --model wlm-anomaly-iforest --version challenger --mlflow-uri http://127.0.0.1:5000
```

For a completely offline, reproducible run of the DVC stages, forecast/anomaly
training uses `--no-mlflow`; those stages save model bundles and metric reports
without changing the MLflow registry. Manual registration remains a separate
explicit operation.

Run the development-only regime-change retraining check without starting
MLflow, writing to a database, or promoting/reloading a model:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_retraining_regime_change.py
```

It reads the repository-local serving-cache bundles and historical dataset,
then writes `reports/success/26_development_retraining_regime_change_20261211.json`.
The cached v1 models are not assumed to be the MLflow v3 champion from the
earlier isolated replay.

Run the worker-trigger integration check against a dedicated disposable
TimescaleDB and MLflow registry:

```powershell
docker compose --env-file scripts\retraining-test-empty.env -p wlm-retrain-integration-20261211 -f docker-compose.retraining-test.yml up -d --build timescaledb mlflow worker
docker compose --env-file scripts\retraining-test-empty.env -p wlm-retrain-integration-20261211 -f docker-compose.retraining-test.yml run --rm fixture
docker compose --env-file scripts\retraining-test-empty.env -p wlm-retrain-integration-20261211 -f docker-compose.retraining-test.yml down --volumes --remove-orphans
```

The empty explicit env file prevents Compose from using the workspace `.env`.
The isolated worker runs the actual monitoring loop and retraining subprocess;
the fixture releases measurements by data-time and seeds forecasts from local
incumbent bundles. No host ports are published, the network has no egress, and
the test never requests model promotion or Telegram delivery. The report is
written to `reports/success/27_worker_retraining_integration_20261211.json`.

## 8. TimescaleDB migrations and database state

For an already-initialized database, the Phase 2 guide documents applying
schema and role scripts without deleting volumes:

```powershell
docker compose exec -T timescaledb sh -lc 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f /docker-entrypoint-initdb.d/001_schema.sql'
docker compose exec -T timescaledb sh -lc 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f /docker-entrypoint-initdb.d/002_roles.sql'
```

For the ground-truth event table and Grafana read-only role, use
`003_ground_truth_events.sql` and `004_grafana_role.sql` as documented in the
roadmap. For the MLflow role/database, see the Phase 6 command above. Init
scripts are not automatically reapplied to an existing Postgres volume.

The Phase 9 forecast-error view, retraining-event update grant, and Grafana
read access to the forecast/monitoring panels are additive migrations. Apply
them to an existing database without deleting its volume:

```powershell
docker compose --profile migrate run --rm db-migrate
```

## 9. FastAPI serving (after model registration)

The API defines `/health`, `/ready`, `/v1/models`, `/v1/forecast`,
`/v1/anomaly`, and `/admin/reload`. Start it from the activated project
environment after champion model bundles are registered and available:

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
.\.venv\Scripts\python.exe -m uvicorn wlm.serving.app:app --host 127.0.0.1 --port 8000 --reload
```

In another terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/ready
Invoke-RestMethod http://127.0.0.1:8000/v1/models
$body = '{"device_id":"tank-01"}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/forecast -ContentType "application/json" -Body $body
```

The API can report `503 Models not loaded yet` until all expected champion
bundles are available. Host-side Settings read DB credentials and
`API_ADMIN_TOKEN` from `.env`; set `MLFLOW_TRACKING_URI` to the host URL above
because `http://mlflow:5000` is for containers. `/admin/reload` requires the
`X-Admin-Token` header and rejects the `CHANGEME` placeholder; set a unique
token in `.env`. Never write the token into this file or a command saved in
shell history.

## 10. Phase 7 integrated serving and worker

Start the full stack and apply the model-output migration to an existing
database volume if it has not already been applied:

```powershell
docker compose up -d timescaledb
docker compose --profile migrate run --rm db-migrate
docker compose up -d --build
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/ready
Start-Process http://127.0.0.1:3000
```

The worker polls every five seconds but predicts only at completed 15-minute
data-time ticks. Forecasts, anomaly scores, and autonomy metrics are stored in
TimescaleDB. The Grafana dashboard is named **Water Level Monitoring**.

Replay historical data through MQTT/Node-RED and inspect the worker and RAM:

```powershell
docker compose --profile tools run --rm replay --file /app/data/raw/historical_90d.parquet --from 2026-09-14 --days 1 --speed 1440
docker compose logs --tail 20 worker
docker stats --no-stream
docker compose exec -T timescaledb sh -lc 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT count(*) FROM forecasts;"'
```

To check persistence, `docker compose down` followed by `docker compose up -d`
preserves named volumes. Do not add `-v` unless you intend to delete database,
Grafana, broker, MLflow artifact, and model-cache data.

## 11. Phase 8 alerts and Telegram

The worker writes alerts to TimescaleDB. Telegram is disabled by default. To
enable it, set `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, and
`TELEGRAM_ENABLED=true` in the local `.env` file; never paste the token into
commands, Git, chat, or logs. Apply the idempotent database role grants, then
recreate the worker after changing `.env`:

```powershell
docker compose --profile migrate run --rm db-migrate
docker compose up -d --build worker
```

Preview the test message without contacting Telegram, then send a real test
only after you have configured the bot and chat:

```powershell
docker compose run --rm worker python -m wlm.alerts.telegram --test --dry-run
docker compose run --rm worker python -m wlm.alerts.telegram --test
```

The sender retries transient failures and Telegram rate limits. Failed
deliveries remain unnotified in the `alerts` table and are retried by the
worker. The Grafana **Alerts** panel shows persisted events.

For an arrival-timing test, the normal worker now logs `alert_decision` with
the alert ID, forecast issue time, and decision wall-clock time, followed by
`telegram_api_ack` with the alert ID, Telegram message ID, and API-ack
wall-clock time. Record the receiving client's first-observed time separately;
an API acknowledgment is not proof of receipt. Synchronize the worker and
receiving-client clocks before the run. The standalone `--test` command only
checks the test-message path and does not prove a predicted-low alert or its
warning lead time. The worker currently accepts `CLOCK_MODE=data`, so a
six-hour end-to-end claim requires wall-clock live telemetry, not accelerated
replay. Twelve synthetic test messages were received. The six-hour lead still requires live evidence.
Do not send until the intended private chat and synchronized receiving client
are confirmed and one predicted-low test alert is explicitly authorized.

For a single individual message, export the worker log from the same real-time
test, verify the device and chat, and record the actual first observation on the
synchronized client and the next critical crossing. Use ISO timestamps with
explicit UTC offsets. Supply those values in PowerShell.

```powershell
python scripts/check_delivery_lead.py .\worker.log --message-id $messageId --received $received --crossing $crossing
```

The offline check links the individual acknowledgment to the predicted-low
decision. It compares the two observations to six hours. It cannot verify clock
synchronization, the telemetry source, or coverage of other crossings.

## 12. Helpful links in the repository

- [Phase 1 Wokwi command sheet](../iot/wokwi/COMMANDS.md)
- [OpenAPI document](./openapi.json)
