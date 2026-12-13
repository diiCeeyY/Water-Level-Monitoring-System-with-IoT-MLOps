"""Offline sensor and time-boundary checks with local serving bundles."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from evaluate_crossing_risk_followup import generation_params

from wlm.data.generator import generate_dataset
from wlm.models.bundle import AnomalyBundle, ForecastBundle
from wlm.serving.deps import Settings
from wlm.serving.service import InferenceService
from wlm.tank import load_tank_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    models = SimpleNamespace(
        forecast_6h=ForecastBundle.load(args.cache / "wlm-forecast-6h"),
        forecast_24h=ForecastBundle.load(args.cache / "wlm-forecast-24h"),
        anomaly=AnomalyBundle.load(args.cache / "wlm-anomaly-iforest"),
    )
    service = InferenceService(
        registry_service=SimpleNamespace(get_container=lambda: models),
        settings=Settings(_env_file=None),
    )
    params = generation_params(861000, 9, [6, 2, 1])
    params["start_time"] = "2033-01-01T00:00:00Z"
    raw, _ = generate_dataset(params, load_tank_config())
    raw["ts"] = pd.to_datetime(raw.ts, utc=True)
    cutoff = pd.Timestamp("2033-01-09T12:00:00Z")
    raw = raw.loc[raw.ts >= cutoff - pd.Timedelta(days=8)].copy()
    device = raw.device_id.iloc[0]
    hour = raw.index[(raw.ts > cutoff - pd.Timedelta(hours=1)) & (raw.ts <= cutoff)]
    assert len(hour) >= 30
    raw.loc[hour, "pump_on"] = False
    raw.loc[hour, "sensor_ok"] = True
    results = []
    for fault in (None, "sensor_frozen", "sensor_blocked", "sensor_spike"):
        frame = raw.copy()
        recent = hour[-30:]
        if fault == "sensor_frozen":
            frame.loc[recent, "distance_cm"] = 30.0
        elif fault == "sensor_blocked":
            frame.loc[recent, "distance_cm"] = [4.0, 4.1] * 15
            frame.loc[recent, "level_pct"] = 100.0
            frame.loc[recent, "volume_l"] = 1178.0
        elif fault == "sensor_spike":
            frame.loc[recent[-3], "distance_cm"] += 80.0
        outputs = []
        for method in (service.generate_forecast, service.generate_anomaly):
            actual = method(device, cutoff, raw_telemetry=frame)
            trimmed = method(device, cutoff, raw_telemetry=frame.loc[frame.ts <= cutoff])
            assert actual == trimmed and actual.as_of == cutoff
            outputs.append(actual)
        forecast, anomaly = outputs
        quality = forecast.data_quality
        assert quality.sensor_fault == fault, (fault, quality)
        assert quality.low_confidence == (fault is not None)
        assert anomaly.diagnosis == (fault or "normal"), anomaly.diagnosis
        results.append(dict(diagnosis=anomaly.diagnosis, quality=quality.model_dump()))
    report = {
        "scope": "Synthetic controls only. No live worker, delivery, or crossing evaluation.",
        "seed": params["seed"],
        "issue_time": cutoff.isoformat(),
        "future_rows_excluded": int((raw.ts > cutoff).sum()),
        "both_endpoints_match_truncated_inputs": True,
        "versions": {k: v.version for k, v in vars(models).items()},
        "sha256": {
            str(p.relative_to(args.cache).as_posix()): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(args.cache.glob("wlm-*/*.joblib"))
        },
        "checks": results,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
