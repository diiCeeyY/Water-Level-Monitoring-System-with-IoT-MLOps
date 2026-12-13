# Phase 1 command sheet

Run the commands below in the VS Code PowerShell terminal. Unless a step says
otherwise, start from the repository root:

```powershell
Set-Location C:\path\to\Water-Level-Monitoring-System-with-IoT-MLOps
```

Replace the example group name `ensa` with your own group identifier. The generated
MQTT prefix is public, so it is not a password or other secret.

## One-time setup

Create `.env` only if you do not already have one. This avoids overwriting an existing
file:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Generate a unique MQTT topic prefix and print the line to add to `.env`:

```powershell
$prefix = .\scripts\new-prefix.ps1 -Group tdia2
"MQTT_TOPIC_PREFIX=$prefix"
```

Open `.env`, replace its example `MQTT_TOPIC_PREFIX` value with the printed value, and
save it. Do not copy any unrelated secrets into the public Wokwi project.

Install or refresh the project dependencies after checking out changes to `pyproject.toml`:

```powershell
python -m pip install -e ".[dev]"
```

Generate `config.h` from `config/tank.yaml` and the prefix saved in `.env`:

```powershell
$prefix = .\scripts\new-prefix.ps1 -Group tdia2
python tools/gen_firmware_config.py --prefix $prefix

python tools/gen_firmware_config.py
Get-Content iot\wokwi\config.h
```

Confirm `MQTT_PREFIX_CONFIGURED true` is in the generated header. If it says `false`,
check `.env` and generate again.

## Run the ESP32 sketch

The current project setup does not provide a terminal command to launch Wokwi. Run the
firmware in the Wokwi simulator UI:

1. Open the saved Wokwi project (or open this folder using the Wokwi VS Code extension).
2. Ensure the project has the latest `sketch.ino`, `controller.h`, `diagram.json`, `libraries.txt`, and
   generated `config.h`. The HC-SR04 must be wired **D5 → TRIG**, **D18 → ECHO**,
   **VIN → VCC**, and **GND → GND**.
3. Start the simulation with Wokwi's play button. Keep it running while checking telemetry.
   The firmware formats timestamps from the UTC Unix clock, independently of the simulator's
   local timezone. If the serial monitor reports that NTP time is not ready, wait for Wi-Fi/NTP
   synchronization before expecting telemetry.
4. Move the distance slider and watch the serial monitor. With the configured tank:
   - `120 cm` should show about `30.0%` and turn the pump indicator on.
   - `25 cm` should show about `93.3%` and turn the pump indicator off.
   - `87 cm` should show about `52.0%` and leave the pump off.

## Test Phase 1

Run all unit tests from the repository root:

```powershell
python -m pytest -q
```

Run only the Phase 1 tests:

```powershell
python -m pytest tests\unit\test_tank_conversion.py tests\unit\test_schema.py tests\unit\test_firmware_config.py tests\unit\test_stream_validation.py -q
```

Lint the Python implementation:

```powershell
python -m ruff check .
```

Check that the Wokwi diagram and measurement schema are valid JSON:

```powershell
Get-Content iot\wokwi\diagram.json -Raw | ConvertFrom-Json | Out-Null
Get-Content schemas\measurement.v1.schema.json -Raw | ConvertFrom-Json | Out-Null
```

## Validate live MQTT messages

Start the Wokwi simulation and wait for `SNTP synchronized`. In a second PowerShell
terminal at the repository root, load the public topic prefix from `.env` and listen
for 60 seconds:

```powershell
$env:MQTT_TOPIC_PREFIX = (Select-String -Path .env -Pattern '^MQTT_TOPIC_PREFIX=' | Select-Object -First 1).Line -replace '^MQTT_TOPIC_PREFIX=', ''
python tools\validate_stream.py --prefix $env:MQTT_TOPIC_PREFIX --host test.mosquitto.org --seconds 60
```

The command prints one JSON result per received telemetry message and a final summary.
Exit code `0` means messages arrived and passed validation; exit code `1` means at least
one was invalid; exit code `2` means no message arrived or the broker connection failed.
The host must match the firmware's public broker (`test.mosquitto.org`). The public
broker is best-effort, so a connection failure can be temporary.

## Forward Wokwi telemetry into the local Docker stack

The stream validator above checks the public broker only. To ingest Wokwi readings into
local Node-RED and TimescaleDB, set `MQTT_PUBLIC_HOST=test.mosquitto.org` in `.env` and
ensure its `MQTT_TOPIC_PREFIX` matches the generated `config.h`. Render the inbound-only
bridge and recreate both services so they load the current settings:

```powershell
.\scripts\render-bridge.ps1
docker compose up -d --force-recreate mosquitto nodered
docker compose ps mosquitto nodered
```

Keep Wokwi running after SNTP sync. A valid live message should update `device_status` to
online and be stored in `measurements`; the worker resolves an active `DEVICE_OFFLINE`
alert on its next watchdog check. Use only synthetic readings with the public broker.

## Measure 30-minute ingestion latency

Keep Wokwi and the MQTT bridge running while capturing the 30-minute window.
The ESP32 refreshes UTC via SNTP every minute. Its MQTT client identifier
includes the topic namespace, so sessions on separate project prefixes can
run concurrently.

```bash
python tools/measure_wokwi_latency.py --output reports/development/wokwi_30min.json
```

The tool queries Wokwi readings for `tank-01` over a 30-minute window and
checks sequence continuity, at least 342 of 360 readings, and a median
`ingested_at - time` strictly below two seconds. It uses the local database
settings from `.env`. For an isolated stack, use `--port`. To verify a
completed capture again, pass its UTC start time with `--start`.
