"""Trace the ETA prerequisite on fresh simulated outages. No notification transport."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from evaluate_crossing_risk_followup import (
    FORECAST_CACHE,
    ROOT,
    build_issue_features,
    generation_params,
    json_write,
    load_forecasters,
    sha256_file,
)

from wlm.data.generator import generate_dataset
from wlm.models.autonomy import compute_a3_forecast_crossing
from wlm.serving.service import InferenceService, Settings
from wlm.tank import load_tank_config
from wlm.training.evaluate_early_warning import find_critical_crossings

H = pd.Timedelta(hours=1)


def run():
    six, day, anomaly = load_forecasters()
    models = SimpleNamespace(forecast_6h=six, forecast_24h=day, anomaly=anomaly)
    service = InferenceService(
        registry_service=SimpleNamespace(get_container=lambda: models),
        settings=Settings(_env_file=None),
    )
    rows = []
    for seed in range(951000, 951008):
        cfg = generation_params(seed, 15, [9, 4, 2])
        cfg.update(
            start_time="2042-01-01T00:00:00Z",
            event_catalogue={
                "supply_outage": dict(
                    event_type="supply_outage", split_counts=[0, 1, 0], duration_hours=[50, 50]
                )
            },
        )
        raw, events = generate_dataset(cfg, load_tank_config(ROOT / "config/tank.yaml"))
        raw["ts"] = pd.to_datetime(raw.ts, utc=True)
        onset = pd.Timestamp(events.start_time.iloc[0])
        end = pd.Timestamp(events.end_time.iloc[0])
        crossings = [t for t in find_critical_crossings(raw) if onset <= t < end]
        row = dict(seed=seed, onset=onset.isoformat(), crossings=len(crossings))
        rows.append(row)
        if not crossings:
            continue
        crossing = crossings[0]
        f, _ = build_issue_features(raw, profile=six.profile)
        f = f.loc[f.time.between(crossing - 48 * H, crossing, inclusive="left")].copy()
        f["six"] = six.predict(f)
        f["day"] = day.predict(f)
        assert np.isfinite(f[["level", "six", "day"]]).all().all()
        f["eta"] = [
            compute_a3_forecast_crossing(level, a, b)
            for level, a, b in zip(f.level, f.six, f.day, strict=True)
        ]
        eligible = f.loc[f.time <= crossing - 6 * H]
        assert len(eligible) >= 168
        last = eligible.iloc[-1]
        tick = last.time
        response = service.generate_forecast(
            "tank-01", tick, raw_telemetry=raw.loc[raw.ts.between(tick - 8 * 24 * H, tick)]
        )
        assert response.as_of == tick
        assert [r.pred_level_pct for r in response.forecasts] == [
            round(float(last.six), 1),
            round(float(last.day), 1),
        ]
        eta = None if pd.isna(last.eta) else round(float(last.eta), 1)
        assert response.autonomy.forecast_eta_h == eta
        row.update(
            crossing=crossing.isoformat(),
            last_issue=tick.isoformat(),
            eligible_times=len(eligible),
            eta_times=int(eligible.eta.notna().sum()),
            eta_after_onset=int((eligible.eta.notna() & eligible.time.ge(onset)).sum()),
            late_eta_times=int((f.eta.notna() & f.time.gt(crossing - 6 * H)).sum()),
            min_6h=float(eligible.six.min()),
            min_24h=float(eligible.day.min()),
            level=response.level_now_pct,
            f6=response.forecasts[0].pred_level_pct,
            f24=response.forecasts[1].pred_level_pct,
            eta=eta,
            low_confidence=response.data_quality.low_confidence,
        )
    report = dict(
        scope="First crossing during each outage. ETA availability before alert rules.",
        hashes={
            h: sha256_file(FORECAST_CACHE / f"wlm-forecast-{h}" / "model.joblib")
            for h in ("6h", "24h")
        },
        runs=rows,
    )
    json_write(ROOT / "reports/success/worker_warning/outage_eta.json", report)
    print([(r["seed"], r["crossings"], r.get("eta_times"), r.get("late_eta_times")) for r in rows])


if __name__ == "__main__":
    run()
