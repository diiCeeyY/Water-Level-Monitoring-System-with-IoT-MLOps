"""Run a read-only presentation against the local API's synthetic replay device."""

import argparse
from datetime import datetime, timedelta
from urllib.parse import urlencode

import httpx


def run(api_url, grafana_url):
    device = "tank-demo-replay"
    with httpx.Client(base_url=api_url, timeout=30) as client:
        client.get("/ready").raise_for_status()
        forecast = client.post("/v1/forecast", json={"device_id": device})
        forecast.raise_for_status()
        data = forecast.json()
        # Request the same issue time even if a newer reading arrives between calls.
        request = {"device_id": device, "as_of": data["as_of"]}
        anomaly = client.post("/v1/anomaly", json=request)
        anomaly.raise_for_status()
        diagnosis = anomaly.json()
    if any(
        row["device_id"] != device or row["as_of"] != data["as_of"] for row in (data, diagnosis)
    ):
        raise ValueError("Responses must describe the same device and time")
    predictions = {item["horizon_h"]: item for item in data["forecasts"]}
    end = datetime.fromisoformat(data["as_of"].replace("Z", "+00:00"))
    start = end - timedelta(days=2)
    query = urlencode(
        {
            "var-device": device,
            "from": int(start.timestamp() * 1000),
            "to": int(end.timestamp() * 1000),
        }
    )
    print(f"Synthetic replay  |  {device}  |  {data['as_of']}")
    print(f"Measured level   {data['level_now_pct']:.1f}%")
    for horizon in (6, 24):
        item = predictions[horizon]
        print(
            f"Forecast +{horizon:2} h   {item['pred_level_pct']:.1f}%   (model v{item['version']})"
        )
    print(f"Diagnosis        {diagnosis['diagnosis']}")
    print(
        f"Anomaly score    {diagnosis['anomaly_score']:.4f}   "
        f"(threshold {diagnosis['threshold']:.4f})"
    )
    print(f"Low confidence   {data['data_quality']['low_confidence']}")
    print(f"Telemetry chart  {grafana_url.rstrip('/')}/d/wlm-main/water-level-monitoring?{query}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--grafana", default="http://127.0.0.1:3000")
    args = parser.parse_args()
    try:
        run(args.api, args.grafana)
    except httpx.HTTPStatusError as exc:
        raise SystemExit(
            f"Replay unavailable. {exc.request.url.path} returned HTTP {exc.response.status_code}. "
            "Check the replay device history and API readiness."
        ) from exc
    except httpx.RequestError as exc:
        raise SystemExit(f"Cannot reach the local API. {exc}") from exc
