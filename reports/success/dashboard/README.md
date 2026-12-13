# Criterion 2 | MQTT publish to Grafana

**PASS for the isolated local simulation on 12 December 2026.** All 12 measurements were observed in TimescaleDB and in a rendered Grafana dashboard within five seconds. The maximum browser time includes completion of the screenshot. No manual refresh was used.

| Measurement | Result |
|---|---:|
| Maximum time to SQL observation | 0.055 s |
| Median time to dashboard capture | 1.216 s |
| Maximum time to dashboard capture | 2.203 s |
| Grafana query errors | 0 |
| Panels populated | 11/11 |

[Initial dashboard](before.png) / [Pump on](publish-01.png) / [Pump off](publish-04.png) / [Slowest capture](publish-08.png) / [SQL, MQTT payloads and Grafana responses](latency.json)

## Scope

A local Python publisher sent synthetic tank-01 payloads every five seconds at MQTT QoS 1. The isolated stack used Mosquitto, the project Node-RED flow, TimescaleDB and Grafana. Each sample used the same host monotonic clock from immediately before publish through database verification, automatic browser queries, visible values, two animation frames and screenshot capture. The test used Chrome with the last 48 hours selected, all panels in view, and the dashboard's provisioned two-second refresh.

The SQL check matches device, timestamp, sequence, level, volume and pump state. Grafana must return the same timestamp and values for the current panels and actual overlay, the correct minute pump state and the independently queried 15-minute history average. The browser checks rendered level, liters and ON/OFF state and requires the expected legends, test alert and populated panels. See the individual screenshots and SQL rows for each sample.

The model panels have a separate update schedule. The fixture loaded 11 days of synthetic measurements and precomputed 576 forecasts, 288 anomaly scores and 576 autonomy estimates from cached models and project logic. Rate and profile autonomy were available. The forecast-based critical ETA was unavailable. One test alert was preloaded for display. This checks panel population and live measurement latency. It does not establish a five-second model recomputation, public Wokwi transport, real hardware, sustained production load or Telegram delivery. No production data volumes, worker or notification services were used.

## Reproduction

Use a Git checkout with the project dependencies, the local serving cache, Docker Compose, Chrome and Python Playwright. The scripts use isolated ports, temporary credentials and new volumes. Build a dedicated Node-RED image from tracked files if the project image is unavailable. Run from the repository root and use a fresh output folder.

```powershell
python -m pip install playwright
docker build -t wlm-dashboard-fixture -f infra/nodered/Dockerfile infra/nodered
$env:WLM_UI_NODE_IMAGE = "wlm-dashboard-fixture"
python scripts/check_dashboard_latency.py --output "$env:TEMP/wlm-measurement-proof"
```

## Individual captures

| Capture | Level | Volume | Pump | SQL (s) | Rendered (s) |
|---|---:|---:|---|---:|---:|
| [01](publish-01.png) | 31.2% | 367.6 L | ON | 0.047 | 1.277 |
| [02](publish-02.png) | 52.4% | 617.3 L | ON | 0.033 | 2.172 |
| [03](publish-03.png) | 71.6% | 843.5 L | ON | 0.028 | 1.254 |
| [04](publish-04.png) | 92.8% | 1093.3 L | OFF | 0.030 | 2.172 |
| [05](publish-05.png) | 67.3% | 792.9 L | OFF | 0.027 | 1.205 |
| [06](publish-06.png) | 43.9% | 517.2 L | OFF | 0.027 | 0.205 |
| [07](publish-07.png) | 32.1% | 378.2 L | ON | 0.028 | 1.223 |
| [08](publish-08.png) | 56.7% | 668.0 L | ON | 0.032 | 2.203 |
| [09](publish-09.png) | 75.4% | 888.3 L | ON | 0.039 | 1.197 |
| [10](publish-10.png) | 90.6% | 1067.4 L | OFF | 0.027 | 0.189 |
| [11](publish-11.png) | 68.1% | 802.3 L | OFF | 0.028 | 1.209 |
| [12](publish-12.png) | 48.2% | 567.8 L | OFF | 0.055 | 0.211 |
