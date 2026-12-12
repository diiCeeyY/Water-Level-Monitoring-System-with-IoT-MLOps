"""Retrospective service check of the two late no-refill shadow decisions."""

import json
from types import SimpleNamespace

import pandas as pd
from check_outage_fallback import (
    OUT,
    ROOT,
    STAGES,
    H,
    generate_dataset,
    generation_params,
    json_write,
    load_forecasters,
    load_tank_config,
)

from wlm.serving.service import InferenceService, Settings


def main():
    six, day, anomaly = load_forecasters()
    models = SimpleNamespace(forecast_6h=six, forecast_24h=day, anomaly=anomaly)
    service = InferenceService(
        registry_service=SimpleNamespace(get_container=lambda: models),
        settings=Settings(_env_file=None),
    )
    results = []
    for stage, (stamp, _, _) in STAGES.items():
        rows = json.loads((OUT / f"{stage}.json").read_text())["runs"]
        for r in rows:
            for m in r["conditional"]["matches"]:
                if m["meets_6h"]:
                    continue
                params = generation_params(r["seed"], 15, [9, 4, 2])
                params.update(
                    start_time=pd.Timestamp(stamp, tz="UTC").isoformat(),
                    event_catalogue={
                        "supply_outage": dict(
                            event_type="supply_outage",
                            split_counts=[0, 1, 0],
                            duration_hours=[50, 50],
                        )
                    },
                )
                raw, _ = generate_dataset(params, load_tank_config(ROOT / "config/tank.yaml"))
                raw["ts"] = pd.to_datetime(raw.ts, utc=True)
                deadline = pd.Timestamp(m["crossing_time"]) - 6 * H
                alert = pd.Timestamp(m["first_alert_time"])
                ticks = []
                for end in sorted({alert, deadline.floor("15min")}):
                    for t in [end - H / 4, end]:
                        sample = raw.loc[raw.ts.between(t - 8 * 24 * H, t)]
                        a = service.generate_anomaly("tank-01", t, raw_telemetry=sample)
                        f = service.generate_forecast("tank-01", t, raw_telemetry=sample)
                        assert a.as_of == t and f.as_of == t
                        ticks.append(
                            dict(
                                time=t.isoformat(),
                                level=f.level_now_pct,
                                diagnosis=a.diagnosis,
                                low_confidence=f.data_quality.low_confidence,
                                profile_eta=f.autonomy.profile_h,
                                forecast_eta=f.autonomy.forecast_eta_h,
                            )
                        )
                results.append(
                    dict(
                        stage=stage,
                        seed=r["seed"],
                        deadline=deadline.isoformat(),
                        decision=alert.isoformat(),
                        ticks=ticks,
                    )
                )
    json_write(OUT / "late.json", results)


if __name__ == "__main__":
    main()
