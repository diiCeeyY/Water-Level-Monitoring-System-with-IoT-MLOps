"""Score the frozen MLflow candidates on the single-use sealed holdout."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
import yaml

from wlm.alerts.engine import plan_transitions
from wlm.alerts.rules import (
    AlertPolicy,
    AlertSignal,
    evaluate_alerts,
    rearmed_alert_types,
    recurring_warning,
)
from wlm.features.anomaly import build_anomaly_features
from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
from wlm.features.recurrence import recurring_low
from wlm.models.autonomy import compute_all_autonomy
from wlm.models.baselines import PersistenceBaseline, SeasonalNaiveBaseline
from wlm.models.bundle import AnomalyBundle, ForecastBundle
from wlm.models.rules import diagnose_dataframe
from wlm.training.evaluate_early_warning import find_critical_crossings
from wlm.training.sealed import evaluate_sealed_once

logger = logging.getLogger(__name__)

SEED = 20261210
SPLIT_DAYS = (63, 12, 15)
CONTEXT_DAYS = 8
DEFAULT_EVALUATION_TYPE = "sealed_holdout_replacement"
DEFAULT_EVALUATION_POLICY = "docs/SEALED_EVALUATION_REPLACEMENT.md"
FROZEN_RUNS = {
    "6h": ("wlm-forecast-6h", "2", "d6b1f595469c4faaabcd920732e55b54"),
    "24h": ("wlm-forecast-24h", "2", "d3c227ba8314471b84533739891e0a59"),
    "anomaly": ("wlm-anomaly-iforest", "1", "f9f212d4674d4a9abe7e9134a7754c04"),
}
EARLY_WARNING_TYPES = {"LEVEL_LOW_PREDICTED", "AUTONOMY_LOW", "PUMP_NO_FLOW"}
BIAS_LIMITS_PP = {"6h": 2.0, "24h": 3.0}


def _mae(values: pd.Series) -> float | None:
    if values.empty:
        return None
    result = float(values.abs().mean())
    return result if np.isfinite(result) else None


def summarize_horizon(
    predictions: pd.DataFrame, events: pd.DataFrame, horizon: str
) -> dict[str, Any]:
    """Compare model and naive errors, with normal/outage and low-level slices."""
    required = {"target_time", "level_now", "y_true", "y_pred", "y_persist", "y_seasonal"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Sealed forecast rows are missing columns: {sorted(missing)}")
    frame = predictions.copy()
    finite = np.isfinite(frame[list(required - {"target_time"})].to_numpy(dtype=float)).all(axis=1)
    frame = frame.loc[finite].copy()
    frame["err"] = frame["y_pred"] - frame["y_true"]
    frame["err_persist"] = frame["y_persist"] - frame["y_true"]
    frame["err_seasonal"] = frame["y_seasonal"] - frame["y_true"]

    outage = pd.Series(False, index=frame.index)
    outage_events = events.loc[events["event_type"].eq("supply_outage")]
    for event in outage_events.itertuples(index=False):
        start = pd.to_datetime(event.start_time, utc=True)
        end = pd.to_datetime(event.end_time, utc=True) + pd.Timedelta(hours=6)
        outage |= frame["target_time"].ge(start) & frame["target_time"].le(end)

    baseline_mae = {
        "persistence": _mae(frame["err_persist"]),
        "seasonal_naive": _mae(frame["err_seasonal"]),
    }
    available_baselines = {name: value for name, value in baseline_mae.items() if value is not None}
    best_baseline_name = (
        min(available_baselines, key=available_baselines.get) if available_baselines else None
    )
    best_baseline_mae = available_baselines.get(best_baseline_name) if best_baseline_name else None

    low = frame["level_now"].lt(40.0)
    low_frame = frame.loc[low]
    low_baselines = {
        "persistence": _mae(low_frame["err_persist"]),
        "seasonal_naive": _mae(low_frame["err_seasonal"]),
    }
    available_low = {name: value for name, value in low_baselines.items() if value is not None}
    best_low_name = min(available_low, key=available_low.get) if available_low else None
    best_low_mae = available_low.get(best_low_name) if best_low_name else None

    normal_frame = frame.loc[~outage]
    outage_frame = frame.loc[outage]
    bias = float(frame["err"].mean()) if not frame.empty else None
    normal_bias = float(normal_frame["err"].mean()) if not normal_frame.empty else None
    outage_bias = float(outage_frame["err"].mean()) if not outage_frame.empty else None
    limit = BIAS_LIMITS_PP[horizon]
    model_mae = _mae(frame["err"])
    low_mae = _mae(low_frame["err"])

    return {
        "rows": int(len(frame)),
        "model_mae_pp": model_mae,
        "baseline_mae_pp": baseline_mae,
        "best_baseline": best_baseline_name,
        "best_baseline_mae_pp": best_baseline_mae,
        "mae_beats_best_naive": (
            model_mae < best_baseline_mae
            if model_mae is not None and best_baseline_mae is not None
            else None
        ),
        "low_level_rows": int(low.sum()),
        "low_level_model_mae_pp": low_mae,
        "low_level_baseline_mae_pp": low_baselines,
        "best_low_level_baseline": best_low_name,
        "best_low_level_baseline_mae_pp": best_low_mae,
        "low_level_mae_not_worse_than_best_naive": (
            low_mae <= best_low_mae if low_mae is not None and best_low_mae is not None else None
        ),
        "normal_rows": int(len(normal_frame)),
        "normal_bias_pp": normal_bias,
        "normal_bias_limit_pp": limit,
        "normal_bias_passed": abs(normal_bias) <= limit if normal_bias is not None else None,
        "outage_rows": int(len(outage_frame)),
        "outage_bias_pp": outage_bias,
        "outage_model_mae_pp": _mae(outage_frame["err"]),
        "pooled_bias_pp": bias,
        "pooled_bias_within_old_2pp_gate": abs(bias) <= 2.0 if bias is not None else None,
    }


def _streak_hours(
    index: int,
    times: pd.Series,
    diagnoses: list[str],
    predicate,
) -> float:
    current = times.iloc[index]
    start = index
    while (
        start > 0
        and index - start < 39
        and times.iloc[start - 1] >= current - pd.Timedelta(hours=7)
    ):
        start -= 1
    if not predicate(diagnoses[index]):
        return 0.0
    oldest = current
    for position in range(index - 1, start - 1, -1):
        if not predicate(diagnoses[position]):
            break
        oldest = times.iloc[position]
    return max(0.0, (current - oldest).total_seconds() / 3600.0)


def _pump_window_stats(raw: pd.DataFrame) -> dict[pd.Timestamp, tuple[float, float, bool]]:
    frame = raw.copy()
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
    valid = frame.loc[
        frame["sensor_ok"].fillna(False).astype(bool)
        & pd.to_numeric(frame["level_pct"], errors="coerce").between(0.0, 100.0)
    ].copy()
    valid["as_of"] = valid["ts"].dt.ceil("15min")
    valid = valid.sort_values("ts", kind="stable")
    grouped = valid.groupby("as_of", sort=False).agg(
        first_level=("level_pct", "first"),
        last_level=("level_pct", "last"),
        pump_seen=("pump_on", "max"),
    )
    return {
        timestamp: (float(row.first_level), float(row.last_level), bool(row.pump_seen))
        for timestamp, row in grouped.iterrows()
    }


def _attach_grid_volume(features: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    if "volume_l" in features:
        return features
    result = features.copy()
    result["volume_l"] = result["time"].map(grid.set_index("time")["volume_l"])
    return result


def replay_production_alerts(
    raw: pd.DataFrame,
    forecast_features: pd.DataFrame,
    anomaly_features: pd.DataFrame,
    forecast_6h: ForecastBundle,
    forecast_24h: ForecastBundle,
    *,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    development: bool = False,
) -> dict[str, Any]:
    """Replay serving alert rules and the production transition planner in memory."""
    policy = AlertPolicy.load()
    frame = forecast_features.copy().reset_index(drop=True)
    frame["pred_6h"] = forecast_6h.predict(frame)
    frame["pred_24h"] = forecast_24h.predict(frame)
    diagnoses = diagnose_dataframe(anomaly_features).astype(str).tolist()
    times = pd.to_datetime(frame["time"], utc=True)
    anomaly_times = pd.to_datetime(anomaly_features["time"], utc=True).reset_index(drop=True)
    if len(frame) != len(anomaly_times) or not times.equals(anomaly_times):
        raise ValueError("Forecast and anomaly feature rows must align by timestamp.")

    pump_stats = _pump_window_stats(raw)
    active_alerts: dict[str, int] = {}
    last_alert_at: dict[str, datetime] = {}
    created: list[dict[str, Any]] = []
    next_id = 1
    replay_start = test_start - pd.Timedelta(hours=48)
    replay_indices = np.flatnonzero(times.ge(replay_start) & times.lt(test_end))
    safe = frame["pred_6h"].gt(policy.thresholds["level_critical_pct"]) & frame["pred_24h"].gt(
        policy.thresholds["level_critical_pct"]
    )
    recurrence = (
        recurring_low(raw, times, policy.thresholds["level_critical_pct"])
        if development
        else np.zeros(len(times), dtype=bool)
    )
    safe_values = (safe & ~recurrence).tolist()
    diagnostic_rows = anomaly_features.reset_index(drop=True)
    if development:
        # The serving API uses the preceding six hours, including rows from
        # the unscored warm-up. Compute it before filtering the decision rows.
        if "outflow_median" not in frame:
            frame["outflow_median"] = frame.outflow_lph.rolling(24, min_periods=1).median()
        raw_ts = pd.to_datetime(raw.ts, utc=True)
        first_reading = raw_ts.min()
        ready_at = first_reading.floor("15min") + pd.Timedelta(days=8)
        safe_values = (safe & ~recurrence & times.ge(ready_at)).tolist()
        valid = (
            raw.loc[raw.sensor_ok & raw.level_pct.notna()]
            .set_index(raw_ts[raw.sensor_ok & raw.level_pct.notna()])
            .sort_index()
        )
        measurements = valid.reindex(times, method="ffill")
    time_values = times.to_numpy(dtype="datetime64[ns]").astype("int64")
    spike_prefix = np.concatenate(
        ([0], np.cumsum(np.fromiter((item == "sensor_spike" for item in diagnoses), dtype=int)))
    )
    one_hour_ns = pd.Timedelta(hours=1).value
    starts = np.searchsorted(time_values, time_values - one_hour_ns, side="left")
    diagnostics_1h = (spike_prefix[np.arange(len(times)) + 1] - spike_prefix[starts]).tolist()

    for index in replay_indices:
        row = frame.iloc[index]
        now = times.iloc[index]
        level = float(row["level"])
        volume = float(row["volume_l"])
        f6 = float(row["pred_6h"])
        f24 = float(row["pred_24h"])
        outflow = float(row.get("outflow_lph_1h", 18.0))
        diagnosis = diagnoses[index]
        valid_frac = float(row.get("valid_frac", 1.0))
        low_confidence = valid_frac < 0.8 or diagnosis.startswith("sensor_")
        if development:
            health = diagnostic_rows.iloc[index]
            valid_frac = 1 - float(health.invalid_frac_1h)
            low_confidence = valid_frac < 0.8 or diagnosis.startswith("sensor_")
            if valid_frac < 0.5 or diagnosis.startswith("sensor_") or not np.isfinite(level):
                # The API would return a sensor refusal here. The worker only
                # evaluates sensor alerts, none of which qualify as warnings.
                safe_values[index] = False
                continue
            outflow = float(row.outflow_median)
        autonomy = compute_all_autonomy(
            level_now=level,
            volume_l_now=volume,
            as_of=now,
            recent_outflow_lph=outflow,
            f6=f6,
            f24=f24,
            profile=forecast_6h.profile,
            capacity_l=policy.tank_capacity_l,
            critical_pct=policy.thresholds["level_critical_pct"],
        )
        history_start = max(0, index - 39)
        history = [
            diagnoses[position]
            for position in range(index, history_start - 1, -1)
            if times.iloc[position] >= now - pd.Timedelta(hours=7)
        ]
        safe_streak = 0
        for position in range(index, max(-1, index - 2), -1):
            if not safe_values[position]:
                break
            safe_streak += 1
        first_level, last_level, pump_seen = pump_stats.get(now, (level, level, False))
        signal = AlertSignal(
            device_id=str(row["device_id"]),
            level_pct=float(measurements.iloc[index].level_pct) if development else level,
            volume_l=float(measurements.iloc[index].volume_l) if development else volume,
            recurring_low=bool(recurrence[index]),
            failed_pump_attempts=int(health.failed_pump_attempts) if development else None,
            autonomy_profile_h=autonomy.a2_profile_hours,
            autonomy_current_rate_h=autonomy.a1_current_rate_hours,
            forecast_eta_h=autonomy.a3_forecast_eta_hours,
            forecast_6h_pct=f6,
            forecast_24h_pct=f24,
            low_confidence=low_confidence,
            diagnoses=tuple(history[:3]),
            normal_streak_hours=_streak_hours(
                index, times, diagnoses, lambda value: value == "normal"
            ),
            healthy_sensor_streak_hours=_streak_hours(
                index, times, diagnoses, lambda value: not value.startswith("sensor_")
            ),
            safe_forecast_streak=safe_streak,
            refill_recovered=pump_seen and last_level - first_level >= 5.0,
            sensor_spikes_1h=int(health.spikes_1h) if development else diagnostics_1h[index],
        )
        candidates = evaluate_alerts(signal, policy)
        rearmed = rearmed_alert_types(signal, policy)
        if development and now < ready_at:
            # The API refuses both horizon predictions. Only an independent
            # direct risk warning is available after one week of observations.
            if (
                now < first_reading + pd.Timedelta(days=7)
                or not recurrence[index]
                or low_confidence
                or signal.level_pct <= policy.thresholds["level_critical_pct"]
            ):
                continue
            candidates = [recurring_warning(signal.device_id)]
            rearmed = set()
        plan = plan_transitions(
            candidates,
            active_alerts,
            last_alert_at,
            rearmed,
            policy.cooldowns_hours,
            now.to_pydatetime(),
        )
        if plan.resolve_ids:
            resolved = set(plan.resolve_ids)
            active_alerts = {
                alert_type: alert_id
                for alert_type, alert_id in active_alerts.items()
                if alert_id not in resolved
            }
        for candidate in plan.create:
            active_alerts[candidate.alert_type] = next_id
            last_alert_at[candidate.alert_type] = now.to_pydatetime()
            if candidate.alert_type in EARLY_WARNING_TYPES:
                created.append(
                    {
                        "time": now.isoformat(),
                        "alert_type": candidate.alert_type,
                        "level_pct": level,
                    }
                )
            next_id += 1

    crossings = [
        crossing for crossing in find_critical_crossings(raw) if test_start <= crossing < test_end
    ]
    lead_results = []
    for crossing in crossings:
        crossing_alerts = [
            alert
            for alert in created
            if crossing - pd.Timedelta(hours=48) <= pd.Timestamp(alert["time"]) <= crossing
        ]
        if crossing_alerts:
            first = min(crossing_alerts, key=lambda alert: alert["time"])
            lead_hours = (crossing - pd.Timestamp(first["time"])).total_seconds() / 3600.0
            lead_results.append(
                {
                    "crossing_time": crossing.isoformat(),
                    "first_alert_time": first["time"],
                    "first_alert_type": first["alert_type"],
                    "lead_time_hours": round(lead_hours, 2),
                    "meets_6h_target": lead_hours >= 6.0,
                }
            )
        else:
            lead_results.append(
                {
                    "crossing_time": crossing.isoformat(),
                    "first_alert_time": None,
                    "first_alert_type": "NONE",
                    "lead_time_hours": 0.0,
                    "meets_6h_target": False,
                }
            )

    test_alerts = [
        alert for alert in created if test_start <= pd.Timestamp(alert["time"]) < test_end
    ]
    false_alerts = [
        alert
        for alert in test_alerts
        if not any(
            crossing - pd.Timedelta(hours=48)
            <= pd.Timestamp(alert["time"])
            <= crossing + pd.Timedelta(hours=0 if development else 12)
            for crossing in crossings
        )
    ]
    false_times = sorted(pd.Timestamp(alert["time"]) for alert in false_alerts)
    false_episodes = (
        0
        if not false_times
        else 1
        + sum(
            current - previous > pd.Timedelta(hours=6)
            for previous, current in zip(false_times, false_times[1:], strict=False)
        )
    )
    weeks = (test_end - test_start).total_seconds() / (7 * 24 * 3600)
    passed = bool(lead_results) and all(row["meets_6h_target"] for row in lead_results)
    count = len(false_alerts) if development else false_episodes
    if development:
        passed = passed and count / weeks <= 1.0
    return {
        **({"false_alerts": len(false_alerts), "decisions": test_alerts} if development else {}),
        "status": "NOT VERIFIED" if not lead_results else ("PASS" if passed else "FAIL"),
        "critical_crossings": lead_results,
        "early_warning_alerts_in_test": len(test_alerts),
        "false_alarm_episodes_in_test": false_episodes,
        "false_alarms_per_week": round(count / weeks, 4 if development else 2),
        "alert_types": sorted({row["alert_type"] for row in test_alerts}),
    }


def score_sealed_holdout(
    measurements_path: str | Path,
    events_path: str | Path,
    params_path: str | Path,
    forecast_6h: ForecastBundle,
    forecast_24h: ForecastBundle,
    anomaly: AnomalyBundle,
    *,
    evaluation_seed: int = SEED,
) -> dict[str, Any]:
    """Compute every frozen sealed metric from the holdout and its unscored context."""
    with Path(params_path).open(encoding="utf-8") as file:
        params = yaml.safe_load(file)
    start = pd.Timestamp(params["generator"]["start_time"])
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    if int(params["generator"]["days"]) != sum(SPLIT_DAYS):
        raise ValueError("Frozen split durations must sum to generator.days.")
    test_start = start + pd.Timedelta(days=sum(SPLIT_DAYS[:2]))
    test_end = start + pd.Timedelta(days=int(params["generator"]["days"]))
    context_start = test_start - pd.Timedelta(days=CONTEXT_DAYS)

    raw = pd.read_parquet(measurements_path)
    raw["ts"] = pd.to_datetime(raw["ts"], utc=True)
    if raw.empty or raw["ts"].min() > context_start or raw["ts"].max() >= test_end:
        raise ValueError("Sealed telemetry does not contain the frozen interval and context.")
    if raw["device_id"].nunique() != 1:
        raise ValueError("Frozen sealed replay expects exactly one simulated device.")
    events = pd.read_parquet(events_path)
    events["start_time"] = pd.to_datetime(events["start_time"], utc=True)
    events["end_time"] = pd.to_datetime(events["end_time"], utc=True)
    events = events.loc[
        events["end_time"].gt(test_start) & events["start_time"].lt(test_end)
    ].copy()

    grid = resample_to_grid(raw)
    forecast_features = build_forecasting_features(grid, profile=forecast_6h.profile)
    forecast_features = _attach_grid_volume(forecast_features, grid)
    prediction_rows: dict[str, pd.DataFrame] = {}
    for horizon, bundle in (("6h", forecast_6h), ("24h", forecast_24h)):
        target = f"target_level_{horizon}"
        horizon_hours = int(horizon.removesuffix("h"))
        target_times = pd.to_datetime(forecast_features["time"], utc=True) + pd.Timedelta(
            hours=horizon_hours
        )
        predictions = bundle.predict(forecast_features)
        persistence = PersistenceBaseline().predict(forecast_features)
        seasonal = SeasonalNaiveBaseline(horizon_hours).predict(forecast_features)
        mask = (
            pd.to_datetime(forecast_features["time"], utc=True).ge(test_start)
            & target_times.lt(test_end)
            & forecast_features[target].notna()
        )
        prediction_rows[horizon] = pd.DataFrame(
            {
                "target_time": target_times.loc[mask].reset_index(drop=True),
                "level_now": forecast_features.loc[mask, "level"].reset_index(drop=True),
                "y_true": forecast_features.loc[mask, target].reset_index(drop=True),
                "y_pred": predictions[mask.to_numpy()],
                "y_persist": persistence[mask.to_numpy()],
                "y_seasonal": seasonal[mask.to_numpy()],
            }
        )

    forecast_reports = {
        horizon: summarize_horizon(rows, events, horizon)
        for horizon, rows in prediction_rows.items()
    }
    anomaly_features = build_anomaly_features(grid, raw=raw, profile=anomaly.profile)
    alert_report = replay_production_alerts(
        raw,
        forecast_features,
        anomaly_features,
        forecast_6h,
        forecast_24h,
        test_start=test_start,
        test_end=test_end,
    )
    criteria = {
        "mae_below_best_naive": _both_horizons(forecast_reports, "mae_beats_best_naive"),
        "low_level_mae_not_worse_than_best_naive": _both_horizons(
            forecast_reports, "low_level_mae_not_worse_than_best_naive"
        ),
        "normal_regime_bias_within_limit": _both_horizons(forecast_reports, "normal_bias_passed"),
        "critical_crossings_have_6h_warning": alert_report["status"],
    }
    gate_values = [
        criteria["mae_below_best_naive"],
        criteria["low_level_mae_not_worse_than_best_naive"],
        criteria["normal_regime_bias_within_limit"],
    ]
    if any(value is False for value in gate_values) or alert_report["status"] == "FAIL":
        overall = "FAIL"
    elif any(value is None for value in gate_values) or alert_report["status"] == "NOT VERIFIED":
        overall = "NOT VERIFIED"
    else:
        overall = "PASS"
    return {
        "seed": evaluation_seed,
        "split_days": list(SPLIT_DAYS),
        "test_start": test_start.isoformat(),
        "test_end_exclusive": test_end.isoformat(),
        "context_start": context_start.isoformat(),
        "candidate_runs": {key: value[2] for key, value in FROZEN_RUNS.items()},
        "forecast": forecast_reports,
        "production_alert_replay": alert_report,
        "acceptance_criteria": criteria,
        "overall_acceptance": overall,
    }


def _both_horizons(reports: dict[str, dict[str, Any]], metric: str) -> bool | None:
    values = [reports[horizon][metric] for horizon in ("6h", "24h")]
    if any(value is None for value in values):
        return None
    return all(value is True for value in values)


def _load_frozen_bundles(
    client: Any, destination: str
) -> tuple[dict[str, ForecastBundle], AnomalyBundle]:
    loaded: dict[str, ForecastBundle] = {}
    anomaly_bundle = None
    for key, (model_name, version, run_id) in FROZEN_RUNS.items():
        registered = client.get_model_version(model_name, version)
        if registered.run_id != run_id:
            raise RuntimeError(f"Frozen {model_name} v{version} run ID has changed.")
        alias_version = client.get_model_version_by_alias(model_name, "champion")
        if alias_version.version != version or alias_version.run_id != run_id:
            raise RuntimeError(f"Frozen {model_name} is no longer the registered champion.")
        path = client.download_artifacts(run_id, "model_bundle", dst_path=destination)
        if key == "anomaly":
            anomaly_bundle = AnomalyBundle.load(path)
            anomaly_bundle.version = version
            if anomaly_bundle.model_name != model_name:
                raise RuntimeError("Frozen anomaly bundle name does not match the registry.")
        else:
            bundle = ForecastBundle.load(path)
            bundle.version = version
            expected_horizon = key
            if bundle.model_name != model_name or bundle.horizon != expected_horizon:
                raise RuntimeError(f"Frozen {key} bundle identity does not match the registry.")
            loaded[key] = bundle
    if anomaly_bundle is None:
        raise RuntimeError("Frozen anomaly bundle was not loaded.")
    return loaded, anomaly_bundle


def _validate_frozen_candidates(client: Any) -> None:
    for model_name, version, run_id in FROZEN_RUNS.values():
        registered = client.get_model_version(model_name, version)
        alias_version = client.get_model_version_by_alias(model_name, "champion")
        if registered.run_id != run_id or alias_version.version != version:
            raise RuntimeError(
                f"Frozen {model_name} v{version} is no longer the champion candidate."
            )
        if alias_version.run_id != run_id:
            raise RuntimeError(f"Frozen {model_name} v{version} has a different champion run.")


def _validate_evaluation_run(
    client: Any,
    run_id: str,
    *,
    seed: int = SEED,
    evaluation_type: str = DEFAULT_EVALUATION_TYPE,
    evaluation_policy: str = DEFAULT_EVALUATION_POLICY,
) -> None:
    run = client.get_run(run_id)
    tags = run.data.tags
    expected_tags = {
        "evaluation_type": evaluation_type,
        "evaluation_seed": str(seed),
        "candidate_6h_run_id": FROZEN_RUNS["6h"][2],
        "candidate_24h_run_id": FROZEN_RUNS["24h"][2],
        "candidate_anomaly_run_id": FROZEN_RUNS["anomaly"][2],
        "evaluation_policy": evaluation_policy,
    }
    if any(tags.get(key) != value for key, value in expected_tags.items()):
        raise RuntimeError("The MLflow run does not match the frozen evaluation configuration.")
    experiment = client.get_experiment(run.info.experiment_id)
    if experiment.name != "wlm-sealed-evaluation":
        raise RuntimeError("Evaluation run belongs to the wrong experiment.")
    matching_runs = client.search_runs(
        [run.info.experiment_id],
        filter_string=f"tags.evaluation_seed = '{seed}'",
        max_results=1000,
    )
    if len(matching_runs) != 1 or matching_runs[0].info.run_id != run_id:
        raise RuntimeError(f"A different MLflow run already exists for evaluation seed {seed}.")


def _log_evaluation_metrics(client: Any, run_id: str, report: dict[str, Any]) -> None:
    for horizon, metrics in report["forecast"].items():
        names = {
            "mae_pp": "model_mae_pp",
            "best_naive_mae_pp": "best_baseline_mae_pp",
            "low_level_mae_pp": "low_level_model_mae_pp",
            "normal_bias_pp": "normal_bias_pp",
            "outage_bias_pp": "outage_bias_pp",
            "pooled_bias_pp": "pooled_bias_pp",
        }
        for metric_name, report_key in names.items():
            value = metrics[report_key]
            if value is not None and np.isfinite(value):
                client.log_metric(run_id, f"sealed_{horizon}_{metric_name}", float(value))
    client.log_metric(
        run_id,
        "sealed_early_warning_false_alarms_per_week",
        float(report["production_alert_replay"]["false_alarms_per_week"]),
    )
    client.set_tag(run_id, "overall_acceptance", report["overall_acceptance"])
    for criterion, result in report["acceptance_criteria"].items():
        client.set_tag(run_id, f"criterion_{criterion}", str(result))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--evaluation-run-id", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--evaluation-type")
    parser.add_argument("--evaluation-policy")
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
    )
    args = parser.parse_args()
    if args.seed == SEED:
        args.data_dir = args.data_dir or Path("data/sealed/replacement-20261210")
        args.output = args.output or Path(
            "reports/success/sealed_evaluation_replacement_20261210.json"
        )
        args.evaluation_type = args.evaluation_type or DEFAULT_EVALUATION_TYPE
        args.evaluation_policy = args.evaluation_policy or DEFAULT_EVALUATION_POLICY
    elif any(
        value is None
        for value in (args.data_dir, args.output, args.evaluation_type, args.evaluation_policy)
    ):
        parser.error(
            "A non-default --seed requires explicit --data-dir, --output, "
            "--evaluation-type, and --evaluation-policy."
        )
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite sealed evaluation report: {args.output}")

    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=args.tracking_uri)
    _validate_frozen_candidates(client)
    _validate_evaluation_run(
        client,
        args.evaluation_run_id,
        seed=args.seed,
        evaluation_type=args.evaluation_type,
        evaluation_policy=args.evaluation_policy,
    )
    for required_file in ("historical_90d.parquet", "events_90d.parquet"):
        if not (args.data_dir / required_file).is_file():
            raise FileNotFoundError(
                f"Replacement holdout is missing {args.data_dir / required_file}"
            )
    evaluation_run_id = args.evaluation_run_id

    def score() -> dict[str, Any]:
        with TemporaryDirectory(prefix="wlm-sealed-models-") as temp:
            bundles, anomaly_bundle = _load_frozen_bundles(client, temp)
            result = score_sealed_holdout(
                args.data_dir / "historical_90d.parquet",
                args.data_dir / "events_90d.parquet",
                args.params,
                bundles["6h"],
                bundles["24h"],
                anomaly_bundle,
                evaluation_seed=args.seed,
            )
            result["evaluation_run_id"] = evaluation_run_id
            result["evaluation_type"] = args.evaluation_type
            result["evaluation_policy"] = args.evaluation_policy
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
            client.log_artifact(evaluation_run_id, str(args.output), artifact_path="evaluation")
            _log_evaluation_metrics(client, evaluation_run_id, result)
            return result

    try:
        result = evaluate_sealed_once([evaluation_run_id], score, client=client)
    except Exception:
        client.set_terminated(evaluation_run_id, status="FAILED")
        raise
    client.set_terminated(evaluation_run_id, status="FINISHED")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
