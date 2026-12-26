"""Replay local candidates on development telemetry only. No registry or live I/O."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
from scripts.evaluate_crossing_risk_followup import generation_params

from wlm.data.generator import generate_dataset
from wlm.features.anomaly import build_anomaly_features
from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
from wlm.models.baselines import SeasonalNaiveBaseline
from wlm.models.bundle import ForecastBundle
from wlm.tank import load_tank_config
from wlm.training.split import load_split_boundaries
from wlm.validation.sealed_eval import replay_production_alerts, summarize_horizon


@dataclass
class _ProfileForecast:
    """Select the horizon's own precomputed features even after warm-up slicing."""

    model: ForecastBundle
    features: pd.DataFrame

    @property
    def horizon(self):
        return self.model.horizon

    def predict(self, frame):
        indexed = self.features.set_index("time", drop=False)
        if not indexed.index.is_unique:
            raise ValueError("Development replay requires one device and unique issue times.")
        aligned = indexed.loc[frame.time]
        return self.model.predict(aligned.reset_index(drop=True))


def _replay_models(grid, models):
    six, day = models
    if six.profile.equals(day.profile):
        return six, day
    return six, _ProfileForecast(day, build_forecasting_features(grid, profile=day.profile))


def replay(raw, models, start, end, events=None):
    raw["ts"] = pd.to_datetime(raw.ts, utc=True)
    grid = resample_to_grid(raw)
    models = _replay_models(grid, models)
    frame = build_forecasting_features(grid, profile=models[0].profile)
    frame["volume_l"] = grid.volume_l
    frame["outflow_median"] = frame.outflow_lph.rolling(24, min_periods=1).median()
    anomaly = build_anomaly_features(grid, raw=raw, profile=models[0].profile)
    result = {}
    if events is not None:
        for model in models:
            h = int(model.horizon[:-1])
            target = frame.time + pd.Timedelta(hours=h)
            rows = pd.DataFrame(
                dict(
                    target_time=target,
                    level_now=frame.level,
                    y_true=frame[f"target_level_{h}h"],
                    y_pred=model.predict(frame),
                    y_persist=frame.level,
                    y_seasonal=SeasonalNaiveBaseline(h).predict(frame),
                )
            )
            rows = rows.loc[frame.time.ge(start) & target.lt(end)]
            result[model.horizon] = summarize_horizon(rows, events, model.horizon)
    else:
        # Stress protocol permits issues only after warm-up and before the tail.
        issue = frame.time.between(start, end - pd.Timedelta(days=1))
        frame, anomaly = frame.loc[issue], anomaly.loc[issue]
        # Keep all crossings and report the additional cold-start exposure
        # separately. The original stress test permits seven days of warm-up,
        # whereas POST /v1/forecast requires eight days.
        ready = frame.time.ge(raw.ts.min().floor("15min") + pd.Timedelta(days=8))
        cold = replay_production_alerts(
            raw,
            frame.loc[ready],
            anomaly.loc[ready],
            *models,
            test_start=start,
            test_end=end,
            development=True,
        )
        result["cold_start"] = summarize_warnings({"warnings": cold})
        result["cold_start"]["first_eligible_issue"] = frame.time.loc[ready].min().isoformat()
        result["cold_start"]["missed_crossings"] = [
            row for row in cold["critical_crossings"] if not row["meets_6h_target"]
        ]
    result["warnings"] = replay_production_alerts(
        raw, frame, anomaly, *models, test_start=start, test_end=end, development=True
    )
    return result


def predicted_warning_counts(warnings):
    """Audit in-window decisions separately from the existing broader benchmark."""
    issued = [
        pd.Timestamp(a["time"])
        for a in warnings["decisions"]
        if a["alert_type"] == "LEVEL_LOW_PREDICTED"
    ]
    previous = None
    timely = fresh = 0
    for crossing in sorted(
        pd.Timestamp(c["crossing_time"]) for c in warnings["critical_crossings"]
    ):
        eligible = [
            t for t in issued if pd.Timedelta(hours=6) <= crossing - t <= pd.Timedelta(hours=48)
        ]
        timely += bool(eligible)
        fresh += any(previous is None or t > previous for t in eligible)
        previous = crossing
    return {"predicted_only_timely": timely, "timely_since_previous_crossing": fresh}


def summarize_warnings(result):
    warnings = result["warnings"]
    crossings = warnings["critical_crossings"]
    leads = [crossing["lead_time_hours"] for crossing in crossings]
    return {
        "status": warnings["status"],
        "critical_crossings": len(crossings),
        "timely_crossings": sum(crossing["meets_6h_target"] for crossing in crossings),
        "minimum_lead_hours": min(leads, default=None),
        "false_alarms_per_week": warnings["false_alarms_per_week"],
        **(predicted_warning_counts(warnings) if "decisions" in warnings else {}),
    }


def stress_replay(seed, *, models, split):
    if seed in (20261, 20261210, 20261211, 20261212):
        raise ValueError("Reserved evaluation seed.")
    params = generation_params(
        seed, 40, [26, 7, 7], initial_level_pct=100, daily_consumption_multiplier=10
    )
    raw, _ = generate_dataset(
        params, replace(load_tank_config("config/tank.yaml"), nominal_flow_lpm=3)
    )
    return replay(raw, models, split.train_start, split.start + pd.Timedelta(days=40))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--save-reports", action="store_true")
    parser.add_argument("--extra-seeds", type=int, nargs="*", default=[])
    args = parser.parse_args()
    models = [ForecastBundle.load(args.models / f"wlm-forecast-{h}h") for h in (6, 24)]
    split = load_split_boundaries()
    for model in models:
        last = (model.metadata or {}).get("training_window", {}).get("last_origin")
        if (
            last is None
            or pd.Timestamp(last) + pd.Timedelta(hours=int(model.horizon[:-1])) >= split.test_start
        ):
            raise ValueError(
                f"Unknown or overlapping {model.horizon} training window. Retrain before replay."
            )
    dev = replay(
        pd.read_parquet("data/raw/historical_90d.parquet"),
        models,
        split.test_start,
        split.end,
        pd.read_parquet("data/raw/events_90d.parquet"),
    )
    if args.save_reports:
        Path("reports/early_warning.json").write_text(
            json.dumps(
                {
                    **dev["warnings"],
                    "target_lead_time_hours": 6,
                    "scope": "development test period",
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        Path("reports/forecast_metrics.json").write_text(
            json.dumps({h: dev[h] for h in ("6h", "24h")}, indent=2, allow_nan=False) + "\n"
        )
    seeds = (20261222, 20261258, 20261259, *args.extra_seeds)
    run = partial(stress_replay, models=models, split=split)
    workers = min(len(seeds), int(os.environ.get("WLM_REPLAY_WORKERS", "1")))
    if workers > 1:
        # Spawn separate processes so native model threads are never forked.
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            stress_results = dict(zip(map(str, seeds), pool.map(run, seeds), strict=True))
    else:
        stress_results = {str(seed): run(seed) for seed in seeds}
    print(
        json.dumps(
            {
                "development": dev,
                "without_warmup_alerts": {
                    seed: result["cold_start"] for seed, result in stress_results.items()
                },
                "heavy_demand": stress_results.pop("20261222"),
                "fresh_heavy_demand": {
                    seed: summarize_warnings(result) for seed, result in stress_results.items()
                },
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
