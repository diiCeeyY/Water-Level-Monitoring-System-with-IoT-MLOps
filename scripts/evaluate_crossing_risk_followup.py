from __future__ import annotations

import argparse
import copy
import hashlib
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from wlm.data import generator as generator_module
from wlm.data.generator import generate_dataset
from wlm.features.anomaly import build_anomaly_features
from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
from wlm.models.autonomy import compute_a3_forecast_crossing
from wlm.models.bundle import AnomalyBundle, ForecastBundle
from wlm.models.rules import diagnose_dataframe
from wlm.tank import TankConfig, load_tank_config
from wlm.training.evaluate_early_warning import find_critical_crossings

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "success"
MODEL_PATH = REPORTS / "16_crossing_risk_candidate_v2.joblib"
METADATA_PATH = REPORTS / "16_crossing_risk_candidate_v2_model.json"
PROTOCOL_PATH = REPORTS / "16_development_crossing_risk_v2_protocol_20261210.json"
RESULTS_PATH = REPORTS / "17_development_crossing_risk_v2_followup_20261210.json"
HISTORICAL_PATH = ROOT / "data" / "raw" / "historical_90d.parquet"
CONFIG_PATH = ROOT / "params.yaml"
FORECAST_CACHE = ROOT / "models" / "serving_cache"

FEATURES = [
    "level",
    "delta_1h",
    "delta_3h",
    "delta_6h",
    "net_rate_pph_1h",
    "net_rate_pph_6h",
    "pump_frac_now",
    "pump_frac_1h",
    "pump_frac_6h",
    "steps_since_pump_on",
    "rise_during_pump_6h",
    "pump_noflow_flag",
    "pump_no_flow_now",
    "valid_frac_1h",
]
FROZEN_THRESHOLD_REFERENCE_SCORE = 0.9138
FROZEN_SEEDS = {
    "ordinary_operation": [20261213, 20261214, 20261215],
    "long_outage_start_level_stress": [20261216, 20261217, 20261218],
    "short_outage_recovery_stress": [20261219, 20261220, 20261221],
    "functioning_pump_heavy_demand_stress": [20261222],
}
TRAIN_START = pd.Timestamp("2026-07-08T00:00:00Z")
TRAIN_ISSUE_END = pd.Timestamp("2026-08-26T00:00:00Z")
CALIBRATION_START = pd.Timestamp("2026-08-27T00:00:00Z")
CALIBRATION_END = pd.Timestamp("2026-09-10T00:00:00Z")
CALIBRATION_SCORE_END = CALIBRATION_END - pd.Timedelta(days=1)
DATA_CUTOFF = pd.Timestamp("2026-09-10T00:00:00Z")
CRITICAL_PCT = 15.0
ALERT_MATCH_HOURS = 48
MINIMUM_LEAD_HOURS = 6
FALSE_EPISODE_GAP_HOURS = 6
RISK_COOLDOWN_HOURS = 6
MAX_FALSE_ALARMS_PER_WEEK = 1.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_forecasters() -> tuple[ForecastBundle, ForecastBundle, AnomalyBundle]:
    forecast_6h = ForecastBundle.load(FORECAST_CACHE / "wlm-forecast-6h")
    forecast_24h = ForecastBundle.load(FORECAST_CACHE / "wlm-forecast-24h")
    anomaly = AnomalyBundle.load(FORECAST_CACHE / "wlm-anomaly-iforest")
    if forecast_6h.profile.empty or forecast_24h.profile.empty:
        raise ValueError("Serving-cache forecast bundles must include consumption profiles.")
    if anomaly.profile is None or anomaly.profile.empty:
        raise ValueError("Serving-cache anomaly bundle must include a consumption profile.")
    return forecast_6h, forecast_24h, anomaly


def build_issue_features(
    raw: pd.DataFrame,
    *,
    profile: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    grid = resample_to_grid(raw)
    forecast_features = build_forecasting_features(grid, profile=profile)
    anomaly_features = build_anomaly_features(grid, raw=raw, profile=profile)
    diagnoses = diagnose_dataframe(anomaly_features).reset_index(drop=True)
    forecast_features = forecast_features.reset_index(drop=True)
    if len(forecast_features) != len(diagnoses):
        raise ValueError("Forecast and anomaly feature rows are not aligned.")
    forecast_features["pump_no_flow_now"] = diagnoses.eq("pump_no_flow").astype("int8")
    forecast_features["time"] = pd.to_datetime(forecast_features["time"], utc=True)
    return forecast_features, diagnoses


def crossing_labels(times: pd.Series, crossings: list[pd.Timestamp]) -> np.ndarray:
    crossing_ns = np.asarray([value.value for value in crossings], dtype=np.int64)
    issue_ns = pd.DatetimeIndex(pd.to_datetime(times, utc=True)).as_unit("ns").asi8
    position = np.searchsorted(crossing_ns, issue_ns, side="right")
    labels = np.zeros(len(issue_ns), dtype=np.int8)
    has_next = position < len(crossing_ns)
    labels[has_next] = (
        crossing_ns[position[has_next]] <= issue_ns[has_next] + pd.Timedelta(hours=24).value
    )
    return labels


def quality_mask(features: pd.DataFrame, diagnoses: pd.Series) -> np.ndarray:
    sensor_fault = diagnoses.astype(str).str.startswith("sensor_").to_numpy()
    valid = features["valid_frac_1h"].to_numpy(dtype=float)
    return np.isfinite(valid) & (valid >= 0.8) & ~sensor_fault


def candidate_alerts(
    *,
    times: pd.Series,
    levels: np.ndarray,
    scores: np.ndarray,
    eligible: np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    active = False
    below_streak = 0
    last_alert: pd.Timestamp | None = None
    for index, timestamp in enumerate(times):
        if not np.isfinite(levels[index]) or levels[index] <= CRITICAL_PCT:
            continue
        if scores[index] < threshold:
            below_streak += 1
            if below_streak >= 2:
                active = False
        else:
            below_streak = 0
        if not eligible[index] or scores[index] < threshold or active:
            continue
        if last_alert is not None and timestamp - last_alert < pd.Timedelta(
            hours=RISK_COOLDOWN_HOURS
        ):
            continue
        alerts.append(
            {
                "time": timestamp,
                "risk_score": float(scores[index]),
                "alert_type": "LEVEL_LOW_PREDICTED",
            }
        )
        active = True
        last_alert = timestamp
    return alerts


def calibration_summary(
    times: pd.Series,
    levels: np.ndarray,
    scores: np.ndarray,
    eligible: np.ndarray,
    crossings: list[pd.Timestamp],
    threshold: float,
) -> dict[str, Any]:
    alerts = candidate_alerts(
        times=times,
        levels=levels,
        scores=scores,
        eligible=eligible,
        threshold=threshold,
    )
    matched, false_episodes = alert_metrics(alerts, crossings)
    duration_weeks = (CALIBRATION_SCORE_END - CALIBRATION_START).total_seconds() / 3600 / 24 / 7
    return {
        "threshold": float(threshold),
        "crossings_warned_at_least_6h": sum(item["meets_6h"] for item in matched),
        "crossing_count": len(crossings),
        "false_alarm_episodes": false_episodes,
        "false_alarms_per_week": false_episodes / duration_weeks,
        "duration_weeks": duration_weeks,
        "alerts": [
            {
                **item,
                "time": item["time"].isoformat(),
            }
            for item in alerts
        ],
        "crossing_matches": matched,
    }


def false_alarm_episode_count(alerts: list[dict[str, Any]], crossings: list[pd.Timestamp]) -> int:
    false_times = []
    for alert in alerts:
        timestamp = alert["time"]
        in_crossing_episode = any(
            crossing - pd.Timedelta(hours=ALERT_MATCH_HOURS)
            <= timestamp
            <= crossing + pd.Timedelta(hours=12)
            for crossing in crossings
        )
        if not in_crossing_episode:
            false_times.append(timestamp)
    if not false_times:
        return 0
    false_times.sort()
    episodes = 1
    for previous, current in zip(false_times, false_times[1:], strict=False):
        if current - previous > pd.Timedelta(hours=FALSE_EPISODE_GAP_HOURS):
            episodes += 1
    return episodes


def alert_metrics(
    alerts: list[dict[str, Any]], crossings: list[pd.Timestamp]
) -> tuple[list[dict[str, Any]], int]:
    matched = []
    for crossing in crossings:
        window_start = crossing - pd.Timedelta(hours=ALERT_MATCH_HOURS)
        candidates = [alert for alert in alerts if window_start <= alert["time"] <= crossing]
        first = min(candidates, key=lambda item: item["time"]) if candidates else None
        lead = (crossing - first["time"]).total_seconds() / 3600 if first is not None else None
        matched.append(
            {
                "crossing_time": crossing.isoformat(),
                "first_alert_time": first["time"].isoformat() if first else None,
                "first_alert_type": first["alert_type"] if first else "NONE",
                "risk_score": first.get("risk_score") if first else None,
                "lead_hours": round(lead, 2) if lead is not None else None,
                "meets_6h": bool(lead is not None and lead >= MINIMUM_LEAD_HOURS),
            }
        )
    return matched, false_alarm_episode_count(alerts, crossings)


def train_candidate(
    historical_raw: pd.DataFrame,
    *,
    profile: pd.DataFrame,
) -> tuple[Any, dict[str, Any]]:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    features, diagnoses = build_issue_features(historical_raw, profile=profile)
    crossings = find_critical_crossings(historical_raw, critical_pct=CRITICAL_PCT)
    labels = crossing_labels(features["time"], crossings)
    times = features["time"]
    training_mask = (
        times.ge(TRAIN_START)
        & times.lt(TRAIN_ISSUE_END)
        & features["level"].gt(CRITICAL_PCT)
        & features["target_level_24h"].notna()
    )
    train_x = features.loc[training_mask, FEATURES]
    train_y = labels[training_mask.to_numpy()]
    if len(train_x) == 0 or len(np.unique(train_y)) != 2:
        raise ValueError("Training partition must contain both crossing and non-crossing labels.")
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1,
                    class_weight="balanced",
                    random_state=42,
                    max_iter=1000,
                ),
            ),
        ]
    )
    pipeline.fit(train_x, train_y)
    details = {
        "training_rows": int(len(train_x)),
        "positive_rows": int(train_y.sum()),
        "prevalence": float(train_y.mean()),
        "training_issue_start": TRAIN_START.isoformat(),
        "training_issue_end_exclusive": TRAIN_ISSUE_END.isoformat(),
        "training_target_end_exclusive": (TRAIN_ISSUE_END + pd.Timedelta(days=1)).isoformat(),
        "features": FEATURES,
    }
    return pipeline, details


def calibrate_candidate(
    pipeline: Any,
    historical_raw: pd.DataFrame,
    *,
    profile: pd.DataFrame,
) -> tuple[float, dict[str, Any]]:
    features, diagnoses = build_issue_features(historical_raw, profile=profile)
    crossings = [
        crossing
        for crossing in find_critical_crossings(historical_raw, critical_pct=CRITICAL_PCT)
        if CALIBRATION_START <= crossing < CALIBRATION_SCORE_END
    ]
    partition = features["time"].ge(CALIBRATION_START) & features["time"].lt(CALIBRATION_SCORE_END)
    issue_rows = features.loc[partition].copy()
    issue_diagnoses = diagnoses.loc[partition].reset_index(drop=True)
    quality = quality_mask(issue_rows, issue_diagnoses)
    levels = issue_rows["level"].to_numpy(dtype=float)
    eligible = quality & np.isfinite(levels) & (levels > CRITICAL_PCT)
    scores = pipeline.predict_proba(issue_rows[FEATURES])[:, 1]
    score_candidates = np.unique(np.quantile(scores[eligible], np.linspace(0, 1, 101)))
    if len(score_candidates) == 0:
        raise ValueError("Calibration partition has no eligible issue-time risk scores.")
    valid = []
    for threshold in score_candidates:
        summary = calibration_summary(
            issue_rows["time"].reset_index(drop=True),
            levels,
            scores,
            eligible,
            crossings,
            float(threshold),
        )
        if summary["false_alarms_per_week"] <= MAX_FALSE_ALARMS_PER_WEEK:
            valid.append(summary)
    if not valid:
        raise ValueError("No calibration threshold satisfies the agreed false-alarm budget.")
    selected = max(
        valid,
        key=lambda item: (
            item["crossings_warned_at_least_6h"],
            -item["false_alarms_per_week"],
            max(
                (record["lead_hours"] or 0.0 for record in item["crossing_matches"]),
                default=0.0,
            ),
            item["threshold"],
        ),
    )
    selected["threshold_selection"] = (
        "Evaluate 101 score-quantile thresholds; maximize calibration crossings warned "
        "at least 6h ahead subject to <=1 false-alarm episode/week; ties prefer fewer "
        "false-alarm episodes/week, longer lead, then a higher score threshold."
    )
    selected["eligible_issue_rows"] = int(eligible.sum())
    return float(selected["threshold"]), selected


def frozen_protocol(
    *,
    threshold: float,
    calibration: dict[str, Any],
    training: dict[str, Any],
    forecast_6h: ForecastBundle,
    forecast_24h: ForecastBundle,
) -> dict[str, Any]:
    script_path = Path(__file__).resolve()
    forecast_artifacts = {}
    for horizon, bundle in (("6h", forecast_6h), ("24h", forecast_24h)):
        bundle_dir = FORECAST_CACHE / f"wlm-forecast-{horizon}"
        forecast_artifacts[horizon] = {
            "model_name": bundle.model_name,
            "version": bundle.version,
            "model_sha256": sha256_file(bundle_dir / "model.joblib"),
            "feature_list_sha256": sha256_file(bundle_dir / "feature_list.json"),
            "profile_sha256": sha256_file(bundle_dir / "profile.json"),
        }
    return {
        "schema_version": 1,
        "evaluation_type": "development_only_crossing_risk_v2",
        "candidate_version": "crossing-risk-v2",
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "development_data_cutoff_exclusive": DATA_CUTOFF.isoformat(),
        "sealed_data_access": False,
        "production_changes": False,
        "mlflow_logging_enabled": False,
        "candidate": {
            "training": training,
            "model_artifact": MODEL_PATH.relative_to(ROOT).as_posix(),
            "model_sha256": sha256_file(MODEL_PATH),
            "preprocessing": [
                "SimpleImputer(strategy=median)",
                "StandardScaler()",
                (
                    "LogisticRegression(C=1, penalty=l2, class_weight=balanced, "
                    "random_state=42, max_iter=1000)"
                ),
            ],
            "features": FEATURES,
            "risk_score_threshold": threshold,
            "score_is_calibrated_probability": False,
            "reconstructed_candidate_note": (
                "The earlier one-off model/evaluator was absent from Git and local model "
                "stores. This is a new candidate; its score 0.913395 at 2026-09-04T01:30Z "
                "is recorded only as a mismatch against the earlier 0.9138 and was not "
                "used for threshold tuning."
            ),
        },
        "calibration": {
            "start": CALIBRATION_START.isoformat(),
            "score_end_exclusive": CALIBRATION_SCORE_END.isoformat(),
            "target_embargo_hours": 24,
            "false_alarm_episode_gap_hours": FALSE_EPISODE_GAP_HOURS,
            "maximum_false_alarm_episodes_per_week": MAX_FALSE_ALARMS_PER_WEEK,
            **calibration,
        },
        "alert_rules": {
            "direct_risk_alert_type": "LEVEL_LOW_PREDICTED",
            "direct_risk_alert_qualifies_as_predicted_low_warning": True,
            "cooldown_hours": RISK_COOLDOWN_HOURS,
            "risk_rearm": "Two consecutive eligible issue times below the frozen threshold.",
            "low_confidence_suppression": "valid_frac_1h >= 0.8 and no sensor_* diagnosis.",
            "matching_window_hours": ALERT_MATCH_HOURS,
            "minimum_qualifying_lead_hours": MINIMUM_LEAD_HOURS,
            "false_alarm_episode_gap_hours": FALSE_EPISODE_GAP_HOURS,
            "ordinary_false_alarm_budget_per_week": MAX_FALSE_ALARMS_PER_WEEK,
        },
        "comparators": {
            "forecast_eta": {
                **forecast_artifacts,
                "method": (
                    "Existing serving-cache 6h/24h bundles; piecewise-linear critical "
                    "crossing ETA; LEVEL_LOW_PREDICTED transition/cooldown semantics."
                ),
            },
            "pump_no_flow": {
                "method": (
                    "Current deterministic diagnosis; requires two consecutive "
                    "pump_no_flow issue steps; 2h cooldown; rearm on measured >=5pp "
                    "recovery while pump active."
                ),
            },
        },
        "evaluation_seeds_and_scenarios": {
            "ordinary_operation": {
                "seeds": FROZEN_SEEDS["ordinary_operation"],
                "days_per_seed": 36,
                "events": "Disabled",
                "scoring_window": "day 8 through the final 24h purge",
                "observed_weeks": 12,
            },
            "long_outage_start_level_stress": [
                {
                    "seed": seed,
                    "days": 90,
                    "target_start_level_pct": band,
                    "outage_duration_hours": 50,
                }
                for seed, band in zip(
                    FROZEN_SEEDS["long_outage_start_level_stress"],
                    ("[25,35)", "[40,70)", "[70,90)"),
                    strict=True,
                )
            ],
            "long_outage_schedule": (
                "In each fixed seed, make one event-free baseline and place the outage "
                "at the first valid baseline reading in its assigned level band in "
                "days 8-10; if absent, record unavailable without substituting."
            ),
            "short_outage_recovery_stress": {
                "seeds": FROZEN_SEEDS["short_outage_recovery_stress"],
                "days_per_seed": 30,
                "outage_duration_hours": 14,
                "schedule": "First valid event-free baseline reading >=70% in days 8-10.",
                "recovery_definition": (
                    ">=5pp level increase within 24h after outage end, with no critical "
                    "crossing from outage start through that recovery window."
                ),
            },
            "functioning_pump_heavy_demand_stress": {
                "seed": FROZEN_SEEDS["functioning_pump_heavy_demand_stress"][0],
                "days": 40,
                "initial_level_pct": 100,
                "daily_consumption_multiplier": 10,
                "nominal_pump_flow_lpm": 3,
                "events": "Disabled",
            },
        },
        "scoring": {
            "same_issue_timestamps": True,
            "training_to_calibration_to_evaluation": True,
            "evaluation_status": "not_started",
            "scored_metrics": (
                "Per-crossing first alert and decision lead; timely crossings; alert "
                "count; false-alarm episodes; ordinary-operation rate over 12 weeks; "
                "scenario-specific outage/recovery facts."
            ),
            "telegram_delivery_claim": False,
        },
        "evaluator": {
            "path": script_path.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(script_path),
        },
    }


def calibration_phase() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    if PROTOCOL_PATH.exists() or RESULTS_PATH.exists():
        raise FileExistsError("Version-2 protocol or results already exist; refusing to overwrite.")
    raw = pd.read_parquet(HISTORICAL_PATH)
    raw["ts"] = pd.to_datetime(raw["ts"], utc=True, errors="raise")
    raw = raw.loc[raw["ts"] < DATA_CUTOFF].copy()
    if raw.empty:
        raise ValueError("Development training/calibration data is empty.")
    forecast_6h, forecast_24h, anomaly_bundle = load_forecasters()
    profile = anomaly_bundle.profile
    if profile is None:
        raise ValueError("Anomaly profile is required for current issue-time diagnoses.")
    pipeline, training = train_candidate(raw, profile=profile)
    joblib.dump(pipeline, MODEL_PATH)
    threshold, calibration = calibrate_candidate(pipeline, raw, profile=profile)
    metadata = {
        "candidate_version": "crossing-risk-v2",
        "feature_columns": FEATURES,
        "training": training,
        "calibration_threshold": threshold,
        "calibration_metrics": calibration,
        "artifact_sha256": sha256_file(MODEL_PATH),
        "training_source": HISTORICAL_PATH.relative_to(ROOT).as_posix(),
        "source_cutoff_exclusive": DATA_CUTOFF.isoformat(),
    }
    json_write(METADATA_PATH, metadata)
    protocol = frozen_protocol(
        threshold=threshold,
        calibration=calibration,
        training=training,
        forecast_6h=forecast_6h,
        forecast_24h=forecast_24h,
    )
    json_write(PROTOCOL_PATH, protocol)
    print(
        json.dumps(
            {
                "candidate_version": "crossing-risk-v2",
                "training_rows": training["training_rows"],
                "training_prevalence": training["prevalence"],
                "threshold": threshold,
                "calibration_false_alarms_per_week": calibration["false_alarms_per_week"],
                "calibration_crossing_matches": calibration["crossing_matches"],
                "model_sha256": sha256_file(MODEL_PATH),
                "protocol": str(PROTOCOL_PATH),
            },
            indent=2,
        )
    )


def empty_catalogue(params: dict[str, Any]) -> dict[str, Any]:
    for specification in params["event_catalogue"].values():
        specification["split_counts"] = [0, 0, 0]
    return params


def generation_params(
    seed: int,
    days: int,
    split_days: list[int],
    *,
    initial_level_pct: float | None = None,
    daily_consumption_multiplier: float | None = None,
) -> dict[str, Any]:
    root_params = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    params = copy.deepcopy(root_params["generator"])
    params.update(
        {
            "seed": seed,
            "days": days,
            "split": {
                "names": ["train", "validation", "test"],
                "days": split_days,
            },
        }
    )
    if initial_level_pct is not None:
        params["initial_level_pct"] = initial_level_pct
    if daily_consumption_multiplier is not None:
        params["daily_consumption_multiplier"] = daily_consumption_multiplier
    return empty_catalogue(params)


def generate_event_free(
    seed: int,
    days: int,
    split_days: list[int],
    *,
    initial_level_pct: float | None = None,
    daily_consumption_multiplier: float | None = None,
    tank: TankConfig | None = None,
) -> pd.DataFrame:
    params = generation_params(
        seed,
        days,
        split_days,
        initial_level_pct=initial_level_pct,
        daily_consumption_multiplier=daily_consumption_multiplier,
    )
    measurements, _ = generate_dataset(params, tank or load_tank_config())
    return measurements


def scheduled_outage(
    *,
    seed: int,
    days: int,
    split_days: list[int],
    duration_hours: int,
    level_band: tuple[float, float] | None = None,
    minimum_level: float | None = None,
) -> tuple[pd.DataFrame | None, pd.DataFrame, dict[str, Any]]:
    baseline = generate_event_free(seed, days, split_days)
    baseline["ts"] = pd.to_datetime(baseline["ts"], utc=True)
    generator_config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["generator"]
    start = pd.Timestamp(generator_config["start_time"])
    elapsed_days = (baseline["ts"] - start).dt.total_seconds() / 86400
    schedule_window = elapsed_days.ge(8) & elapsed_days.lt(10)
    valid = baseline["sensor_ok"].astype(bool) & baseline["level_pct"].notna()
    if level_band is not None:
        selected_level = baseline["level_pct"].ge(level_band[0]) & baseline["level_pct"].lt(
            level_band[1]
        )
    else:
        selected_level = baseline["level_pct"].ge(float(minimum_level))
    eligible = baseline.loc[schedule_window & valid & selected_level]
    if eligible.empty:
        return None, baseline, {"status": "unavailable", "reason": "level_band_not_reached"}
    row = eligible.iloc[0]
    start_step = int(row["seq"])
    interval_seconds = 60
    duration_steps = int(duration_hours * 3600 / interval_seconds)
    event_start = datetime.fromtimestamp(start.timestamp(), tz=timezone.utc) + timedelta(
        seconds=start_step * interval_seconds
    )
    event_end = event_start + timedelta(seconds=duration_steps * interval_seconds)
    event = {
        "event_id": 1,
        "scenario": "supply_outage",
        "event_type": "supply_outage",
        "split": "train",
        "start_step": start_step,
        "end_step": start_step + duration_steps,
        "start_time": event_start,
        "end_time": event_end,
        "params": {"subtype": "scheduled_development_stress"},
    }
    params = generation_params(seed, days, split_days)
    original_allocator = generator_module.allocate_events
    try:
        generator_module.allocate_events = lambda **kwargs: [event]
        measurements, _ = generate_dataset(params, load_tank_config())
    finally:
        generator_module.allocate_events = original_allocator
    measurements["ts"] = pd.to_datetime(measurements["ts"], utc=True)
    actual_start = measurements.loc[measurements["seq"].eq(start_step)]
    return (
        measurements,
        baseline,
        {
            "status": "available",
            "seed": seed,
            "event_start": event_start.isoformat(),
            "event_end": event_end.isoformat(),
            "duration_hours": duration_hours,
            "baseline_start_level_pct": float(row["level_pct"]),
            "scenario_start_level_pct": (
                float(actual_start["level_pct"].iloc[0])
                if not actual_start.empty and pd.notna(actual_start["level_pct"].iloc[0])
                else None
            ),
            "start_step": start_step,
        },
    )


def issue_alerts(
    *,
    features: pd.DataFrame,
    diagnoses: pd.Series,
    scores: np.ndarray,
    forecast_6h_values: np.ndarray,
    forecast_24h_values: np.ndarray,
    pump_recovered: np.ndarray,
    threshold: float,
    first_issue: pd.Timestamp,
    final_issue: pd.Timestamp,
) -> dict[str, list[dict[str, Any]]]:
    timestamps = features["time"]
    levels = features["level"].to_numpy(dtype=float)
    quality = quality_mask(features, diagnoses.reset_index(drop=True))
    eligible = quality & np.isfinite(levels) & (levels > CRITICAL_PCT)
    eta_values = np.array(
        [
            compute_a3_forecast_crossing(level, f6, f24, critical_pct=CRITICAL_PCT)
            if np.isfinite(level) and np.isfinite(f6) and np.isfinite(f24)
            else None
            for level, f6, f24 in zip(levels, forecast_6h_values, forecast_24h_values, strict=True)
        ],
        dtype=object,
    )
    diag_values = diagnoses.astype(str).to_numpy()
    valid_issue = timestamps.ge(first_issue) & timestamps.lt(final_issue)
    indices = np.flatnonzero(valid_issue.to_numpy())
    paths = {
        "forecast_eta": [],
        "pump_no_flow": [],
        "direct_crossing_risk": [],
    }
    states = {
        "forecast_eta": {"active": False, "last": None, "safe_streak": 0},
        "pump_no_flow": {"active": False, "last": None},
        "direct_crossing_risk": {"active": False, "last": None, "below_streak": 0},
    }
    cooldown = {"forecast_eta": 6, "pump_no_flow": 2, "direct_crossing_risk": 6}
    for index in indices:
        now = timestamps.iloc[index]
        forecast_eta = eta_values[index]
        safe_forecast = (
            np.isfinite(forecast_6h_values[index])
            and np.isfinite(forecast_24h_values[index])
            and forecast_6h_values[index] > CRITICAL_PCT
            and forecast_24h_values[index] > CRITICAL_PCT
        )
        forecast_state = states["forecast_eta"]
        forecast_state["safe_streak"] = forecast_state["safe_streak"] + 1 if safe_forecast else 0
        if forecast_state["safe_streak"] >= 2:
            forecast_state["active"] = False
        if (
            eligible[index]
            and forecast_eta is not None
            and float(forecast_eta) <= 24
            and not forecast_state["active"]
            and (
                forecast_state["last"] is None
                or now - forecast_state["last"] >= pd.Timedelta(hours=cooldown["forecast_eta"])
            )
        ):
            paths["forecast_eta"].append(
                {"time": now, "alert_type": "LEVEL_LOW_PREDICTED", "eta_hours": float(forecast_eta)}
            )
            forecast_state["active"] = True
            forecast_state["last"] = now

        pump_state = states["pump_no_flow"]
        if pump_recovered[index]:
            pump_state["active"] = False
        consecutive_no_flow = (
            index > 0
            and diag_values[index] == "pump_no_flow"
            and diag_values[index - 1] == "pump_no_flow"
        )
        if (
            consecutive_no_flow
            and not pump_state["active"]
            and (
                pump_state["last"] is None
                or now - pump_state["last"] >= pd.Timedelta(hours=cooldown["pump_no_flow"])
            )
        ):
            paths["pump_no_flow"].append({"time": now, "alert_type": "PUMP_NO_FLOW"})
            pump_state["active"] = True
            pump_state["last"] = now

        risk_state = states["direct_crossing_risk"]
        if np.isfinite(levels[index]) and levels[index] > CRITICAL_PCT:
            if scores[index] < threshold:
                risk_state["below_streak"] += 1
                if risk_state["below_streak"] >= 2:
                    risk_state["active"] = False
            else:
                risk_state["below_streak"] = 0
            if (
                eligible[index]
                and scores[index] >= threshold
                and not risk_state["active"]
                and (
                    risk_state["last"] is None
                    or now - risk_state["last"]
                    >= pd.Timedelta(hours=cooldown["direct_crossing_risk"])
                )
            ):
                paths["direct_crossing_risk"].append(
                    {
                        "time": now,
                        "alert_type": "LEVEL_LOW_PREDICTED",
                        "risk_score": float(scores[index]),
                    }
                )
                risk_state["active"] = True
                risk_state["last"] = now
    return paths


def pump_recovery_flags(raw: pd.DataFrame, times: pd.Series) -> np.ndarray:
    frame = raw.copy()
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True, errors="raise")
    frame = frame.sort_values("ts", kind="stable").reset_index(drop=True)
    frame = frame.loc[
        frame["sensor_ok"].fillna(False).astype(bool) & frame["level_pct"].notna()
    ].reset_index(drop=True)
    time_ns = frame["ts"].astype("int64").to_numpy()
    levels = frame["level_pct"].to_numpy(dtype=float)
    pump = frame["pump_on"].fillna(False).astype(bool).to_numpy()
    result = np.zeros(len(times), dtype=bool)
    window_ns = pd.Timedelta(minutes=15).value
    for index, timestamp in enumerate(times):
        right = np.searchsorted(time_ns, timestamp.value, side="right")
        left = np.searchsorted(time_ns, timestamp.value - window_ns, side="right")
        if right <= left:
            continue
        result[index] = bool(pump[left:right].any() and levels[right - 1] - levels[left] >= 5)
    return result


def score_dataset(
    raw: pd.DataFrame,
    *,
    seed: int,
    days: int,
    pipeline: Any,
    threshold: float,
    forecast_6h: ForecastBundle,
    forecast_24h: ForecastBundle,
    anomaly_bundle: AnomalyBundle,
    scenario_details: dict[str, Any],
) -> dict[str, Any]:
    raw = raw.copy()
    raw["ts"] = pd.to_datetime(raw["ts"], utc=True)
    grid_start = raw["ts"].min().floor("D")
    first_issue = grid_start + pd.Timedelta(days=7)
    final_issue = grid_start + pd.Timedelta(days=days - 1)
    features, diagnoses = build_issue_features(raw, profile=anomaly_bundle.profile)
    # Add the issue-time diagnosis before any forecaster bundle checks its feature list.
    forecast_6h_values = forecast_6h.predict(features)
    forecast_24h_values = forecast_24h.predict(features)
    scores = pipeline.predict_proba(features[FEATURES])[:, 1]
    recovery_flags = pump_recovery_flags(raw, features["time"])
    crossings = find_critical_crossings(raw, critical_pct=CRITICAL_PCT)
    alerts = issue_alerts(
        features=features,
        diagnoses=diagnoses,
        scores=scores,
        forecast_6h_values=forecast_6h_values,
        forecast_24h_values=forecast_24h_values,
        pump_recovered=recovery_flags,
        threshold=threshold,
        first_issue=first_issue,
        final_issue=final_issue,
    )
    path_results = {}
    for name, path_alerts in alerts.items():
        matched, false_episodes = alert_metrics(path_alerts, crossings)
        path_results[name] = {
            "alerts": len(path_alerts),
            "false_alarm_episodes": false_episodes,
            "crossings": matched,
        }
    recovery = None
    if (
        scenario_details.get("status") == "available"
        and scenario_details.get("duration_hours") == 14
    ):
        event_end = pd.Timestamp(scenario_details["event_end"])
        end_window = raw.loc[
            raw["ts"].gt(event_end) & raw["ts"].le(event_end + pd.Timedelta(hours=24))
        ]
        start_level = scenario_details.get("scenario_start_level_pct")
        end_level = (
            float(end_window["level_pct"].dropna().iloc[-1])
            if not end_window["level_pct"].dropna().empty
            else None
        )
        recovery = {
            "start_level_pct": start_level,
            "level_at_24h_after_outage_end_pct": end_level,
            "increase_pp": (
                round(end_level - start_level, 2)
                if end_level is not None and start_level is not None
                else None
            ),
            "recovered": bool(
                end_level is not None
                and start_level is not None
                and end_level - start_level >= 5
                and not any(
                    pd.Timestamp(scenario_details["event_start"])
                    <= crossing
                    <= event_end + pd.Timedelta(hours=24)
                    for crossing in crossings
                )
            ),
        }
    return {
        "seed": seed,
        "days": days,
        "scoring_start": first_issue.isoformat(),
        "scoring_end_exclusive": final_issue.isoformat(),
        "crossings": [crossing.isoformat() for crossing in crossings],
        "scenario": scenario_details,
        "recovery": recovery,
        "paths": path_results,
    }


def evaluate_phase() -> None:
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError("Run --phase calibrate first to freeze the candidate and protocol.")
    if RESULTS_PATH.exists():
        raise FileExistsError("Follow-up results already exist; refusing to rescore frozen seeds.")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol["scoring"]["evaluation_status"] != "not_started":
        raise ValueError("Protocol status is not not_started; refusing to rescore.")
    if protocol["evaluator"]["sha256"] != sha256_file(Path(__file__).resolve()):
        raise ValueError("Evaluator changed after freezing; refusing to score.")
    if protocol["candidate"]["model_sha256"] != sha256_file(MODEL_PATH):
        raise ValueError("Candidate model changed after freezing; refusing to score.")
    pipeline = joblib.load(MODEL_PATH)
    threshold = float(protocol["candidate"]["risk_score_threshold"])
    forecast_6h, forecast_24h, anomaly_bundle = load_forecasters()
    base_tank = load_tank_config()
    output = {
        "schema_version": 1,
        "evaluation_type": "development_only_crossing_risk_v2_followup",
        "candidate_version": protocol["candidate_version"],
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "candidate_model_sha256": sha256_file(MODEL_PATH),
        "evaluator_sha256": sha256_file(Path(__file__).resolve()),
        "sealed_data_access": False,
        "production_changes": False,
        "threshold_selection_on_followup_seeds": False,
        "ordinary_operation": {
            "observed_weeks": 12,
            "paths": {},
            "runs": [],
        },
        "stress_scenarios": [],
    }
    ordinary_totals = {
        key: {"alerts": 0, "false_alarm_episodes": 0, "crossings": 0}
        for key in ("forecast_eta", "pump_no_flow", "direct_crossing_risk")
    }
    for seed in FROZEN_SEEDS["ordinary_operation"]:
        raw = generate_event_free(seed, 36, [22, 7, 7])
        scenario = {"status": "available", "events": "disabled"}
        result = score_dataset(
            raw,
            seed=seed,
            days=36,
            pipeline=pipeline,
            threshold=threshold,
            forecast_6h=forecast_6h,
            forecast_24h=forecast_24h,
            anomaly_bundle=anomaly_bundle,
            scenario_details=scenario,
        )
        output["ordinary_operation"]["runs"].append(result)
        for path, metrics in result["paths"].items():
            ordinary_totals[path]["alerts"] += metrics["alerts"]
            ordinary_totals[path]["false_alarm_episodes"] += metrics["false_alarm_episodes"]
            ordinary_totals[path]["crossings"] += len(metrics["crossings"])
    output["ordinary_operation"]["paths"] = {
        path: {
            **totals,
            "false_alarms_per_week": totals["false_alarm_episodes"] / 12,
            "budget_met": totals["false_alarm_episodes"] / 12 <= MAX_FALSE_ALARMS_PER_WEEK,
        }
        for path, totals in ordinary_totals.items()
    }

    bands = ((25.0, 35.0), (40.0, 70.0), (70.0, 90.0))
    for seed, band in zip(FROZEN_SEEDS["long_outage_start_level_stress"], bands, strict=True):
        outage_raw, _, details = scheduled_outage(
            seed=seed,
            days=90,
            split_days=[63, 14, 13],
            duration_hours=50,
            level_band=band,
        )
        if outage_raw is None:
            output["stress_scenarios"].append({"name": "long_outage_start_level_stress", **details})
            continue
        output["stress_scenarios"].append(
            {
                "name": "long_outage_start_level_stress",
                **score_dataset(
                    outage_raw,
                    seed=seed,
                    days=90,
                    pipeline=pipeline,
                    threshold=threshold,
                    forecast_6h=forecast_6h,
                    forecast_24h=forecast_24h,
                    anomaly_bundle=anomaly_bundle,
                    scenario_details=details,
                ),
            }
        )

    for seed in FROZEN_SEEDS["short_outage_recovery_stress"]:
        outage_raw, _, details = scheduled_outage(
            seed=seed,
            days=30,
            split_days=[18, 6, 6],
            duration_hours=14,
            minimum_level=70.0,
        )
        if outage_raw is None:
            output["stress_scenarios"].append({"name": "short_outage_recovery_stress", **details})
            continue
        output["stress_scenarios"].append(
            {
                "name": "short_outage_recovery_stress",
                **score_dataset(
                    outage_raw,
                    seed=seed,
                    days=30,
                    pipeline=pipeline,
                    threshold=threshold,
                    forecast_6h=forecast_6h,
                    forecast_24h=forecast_24h,
                    anomaly_bundle=anomaly_bundle,
                    scenario_details=details,
                ),
            }
        )

    heavy_seed = FROZEN_SEEDS["functioning_pump_heavy_demand_stress"][0]
    heavy_params = generation_params(heavy_seed, 40, [26, 7, 7], initial_level_pct=100)
    heavy_params["daily_consumption_multiplier"] = 10
    heavy_measurements, _ = generate_dataset(heavy_params, replace(base_tank, nominal_flow_lpm=3))
    heavy_result = score_dataset(
        heavy_measurements,
        seed=heavy_seed,
        days=40,
        pipeline=pipeline,
        threshold=threshold,
        forecast_6h=forecast_6h,
        forecast_24h=forecast_24h,
        anomaly_bundle=anomaly_bundle,
        scenario_details={
            "status": "available",
            "events": "disabled",
            "scenario_label": "functioning but undersized pump under heavy demand",
            "initial_level_pct": 100,
            "daily_consumption_multiplier": 10,
            "nominal_pump_flow_lpm": 3,
        },
    )
    output["stress_scenarios"].append(
        {"name": "functioning_pump_heavy_demand_stress", **heavy_result}
    )
    json_write(RESULTS_PATH, output)
    protocol["scoring"]["evaluation_status"] = "completed_once"
    protocol["scoring"]["results_sha256"] = sha256_file(RESULTS_PATH)
    json_write(PROTOCOL_PATH, protocol)
    print(
        json.dumps(
            {
                "results_path": str(RESULTS_PATH),
                "ordinary_false_alarms": output["ordinary_operation"]["paths"],
                "stress_scenarios": [
                    {
                        "name": item["name"],
                        "status": item.get("scenario", {}).get("status", item.get("status")),
                        "crossings": item.get("crossings"),
                    }
                    for item in output["stress_scenarios"]
                ],
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("calibrate", "evaluate"), required=True)
    args = parser.parse_args()
    if args.phase == "calibrate":
        calibration_phase()
    else:
        evaluate_phase()


if __name__ == "__main__":
    main()
