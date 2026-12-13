from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scripts.evaluate_crossing_risk_followup import (
    FEATURES,
    MODEL_PATH,
    RESULTS_PATH,
    build_issue_features,
    generation_params,
    load_forecasters,
    quality_mask,
    sha256_file,
)

from wlm.data.generator import generate_dataset
from wlm.tank import load_tank_config
from wlm.training.evaluate_early_warning import find_critical_crossings

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = (
    ROOT / "reports" / "success" / "16_development_crossing_risk_v2_protocol_20261210.json"
)
OUTPUT_PATH = (
    ROOT / "reports" / "success" / "18_heavy_demand_crossing_deadline_diagnostic_20261210.json"
)
SEED = 20261222
SCENARIO_DAYS = 40
SCORING_START = pd.Timestamp("2026-07-08T00:00:00Z")
CRITICAL_PCT = 15.0
RECOVERY_HOURS = 24
DEADLINE_HOURS = 6
RECOVERY_CONTROL_GAP_STEPS = 24


def issue_index_at_or_before(features: pd.DataFrame, time: pd.Timestamp) -> int:
    indices = np.flatnonzero(features["time"].le(time).to_numpy())
    if len(indices) == 0:
        raise ValueError(f"No issue-time feature row exists at or before {time}.")
    return int(indices[-1])


def event_outcome(first_alert: dict[str, Any]) -> str:
    if first_alert["meets_6h"]:
        return "timely"
    if first_alert["first_alert_time"] is not None:
        return "late"
    return "no_warning"


def feature_snapshot(
    *,
    features: pd.DataFrame,
    diagnoses: pd.Series,
    scores: np.ndarray,
    quality: np.ndarray,
    index: int,
    threshold: float,
    raw: pd.DataFrame,
) -> dict[str, Any]:
    row = features.iloc[index]
    timestamp = row["time"]
    preceding = raw.loc[raw["ts"].le(timestamp)]
    pump_on = bool(preceding["pump_on"].iloc[-1]) if not preceding.empty else None
    snapshot = {
        "issue_time": timestamp.isoformat(),
        "level_pct": _number(row["level"]),
        "level_12h_before_pct": _number(features.iloc[index - 48]["level"])
        if index >= 48
        else None,
        "level_24h_before_pct": _number(features.iloc[index - 96]["level"])
        if index >= 96
        else None,
        "delta_1h_pp": _number(row["delta_1h"]),
        "delta_3h_pp": _number(row["delta_3h"]),
        "delta_6h_pp": _number(row["delta_6h"]),
        "delta_24h_pp": _number(row["delta_24h"]),
        "net_rate_1h_pph": _number(row["net_rate_pph_1h"]),
        "net_rate_6h_pph": _number(row["net_rate_pph_6h"]),
        "pump_on_at_issue": pump_on,
        "pump_frac_1h": _number(row["pump_frac_1h"]),
        "pump_frac_6h": _number(row["pump_frac_6h"]),
        "pump_no_flow_now": bool(row["pump_no_flow_now"]),
        "diagnosis": str(diagnoses.iloc[index]),
        "valid_frac_1h": _number(row["valid_frac_1h"]),
        "quality_eligible": bool(quality[index]),
        "risk_score": float(scores[index]),
        "risk_score_at_or_above_threshold": bool(scores[index] >= threshold),
    }
    return snapshot


def _number(value: Any) -> float | None:
    return float(value) if pd.notna(value) else None


def crossing_trace(
    *,
    crossing: pd.Timestamp,
    match_by_path: dict[str, dict[str, Any]],
    features: pd.DataFrame,
    diagnoses: pd.Series,
    scores: np.ndarray,
    quality: np.ndarray,
    threshold: float,
    raw: pd.DataFrame,
    scoring_start: pd.Timestamp,
    scoring_end: pd.Timestamp,
) -> dict[str, Any]:
    deadline = crossing - pd.Timedelta(hours=DEADLINE_HOURS)
    deadline_index = issue_index_at_or_before(features, deadline)
    deadline_snapshot = feature_snapshot(
        features=features,
        diagnoses=diagnoses,
        scores=scores,
        quality=quality,
        index=deadline_index,
        threshold=threshold,
        raw=raw,
    )
    crossing_rows = raw.loc[
        raw["ts"].eq(crossing)
        & raw["sensor_ok"].fillna(False).astype(bool)
        & raw["level_pct"].notna()
    ]
    after_crossing = raw.loc[
        raw["ts"].gt(crossing)
        & raw["ts"].le(crossing + pd.Timedelta(hours=RECOVERY_HOURS))
        & raw["sensor_ok"].fillna(False).astype(bool)
        & raw["level_pct"].notna()
    ]
    recovered = after_crossing.loc[after_crossing["level_pct"].gt(CRITICAL_PCT)]
    recovery_time = (
        (recovered["ts"].iloc[0] - crossing).total_seconds() / 3600 if not recovered.empty else None
    )
    recovery_level = float(recovered["level_pct"].iloc[0]) if not recovered.empty else None
    crossing_level = float(crossing_rows["level_pct"].iloc[-1]) if not crossing_rows.empty else None
    crossing_pump_on = bool(crossing_rows["pump_on"].iloc[-1]) if not crossing_rows.empty else None
    rebound_pump_on = bool(recovered["pump_on"].iloc[0]) if not recovered.empty else None
    paths = {}
    for path, match in match_by_path.items():
        alert = match["first_alert_time"]
        alert_snapshot = None
        if alert:
            alert_index = issue_index_at_or_before(features, pd.Timestamp(alert))
            alert_snapshot = feature_snapshot(
                features=features,
                diagnoses=diagnoses,
                scores=scores,
                quality=quality,
                index=alert_index,
                threshold=threshold,
                raw=raw,
            )
        delay_after_deadline = None
        if alert:
            delay_after_deadline = (pd.Timestamp(alert) - deadline).total_seconds() / 3600
        paths[path] = {
            "first_alert_time": alert,
            "lead_hours": match["lead_hours"],
            "outcome": event_outcome(match),
            "hours_from_deadline_to_first_alert": (
                round(delay_after_deadline, 2) if delay_after_deadline is not None else None
            ),
            "first_alert_features": alert_snapshot,
        }
    return {
        "crossing_time": crossing.isoformat(),
        "deadline_time": deadline.isoformat(),
        "deadline_issue_time_in_scored_window": (
            pd.Timestamp(deadline_snapshot["issue_time"]) >= scoring_start
            and pd.Timestamp(deadline_snapshot["issue_time"]) < scoring_end
            and pd.Timestamp(deadline_snapshot["issue_time"]) <= deadline
        ),
        "scoring_eligible": crossing >= scoring_start,
        "deadline_issue_features": deadline_snapshot,
        "paths": paths,
        "observed_level_at_crossing_pct": crossing_level,
        "pump_on_at_crossing": crossing_pump_on,
        "first_rebound_above_critical_within_24h": (
            {
                "time": recovered["ts"].iloc[0].isoformat(),
                "level_pct": recovery_level,
                "hours_after_crossing": round(recovery_time, 3),
                "pump_on": rebound_pump_on,
            }
            if recovery_time is not None
            else None
        ),
    }


def group_summary(
    traces: list[dict[str, Any]],
    *,
    category: str,
    threshold: float,
) -> dict[str, Any]:
    selected = [
        trace
        for trace in traces
        if trace["scoring_eligible"]
        and trace["paths"]["direct_crossing_risk"]["outcome"] == category
    ]
    snapshots = [trace["deadline_issue_features"] for trace in selected]

    def values(key: str) -> np.ndarray:
        return np.asarray(
            [item[key] for item in snapshots if item[key] is not None],
            dtype=float,
        )

    result: dict[str, Any] = {"count": len(selected), "threshold": threshold}
    for key in (
        "level_pct",
        "delta_1h_pp",
        "delta_3h_pp",
        "delta_6h_pp",
        "delta_24h_pp",
        "net_rate_6h_pph",
        "pump_frac_1h",
        "pump_frac_6h",
        "risk_score",
    ):
        array = values(key)
        result[key] = (
            {
                "median": round(float(np.median(array)), 3),
                "q1": round(float(np.quantile(array, 0.25)), 3),
                "q3": round(float(np.quantile(array, 0.75)), 3),
            }
            if len(array)
            else None
        )
    result["pump_on_at_deadline_count"] = sum(
        item["pump_on_at_issue"] is True for item in snapshots
    )
    result["quality_eligible_count"] = sum(item["quality_eligible"] for item in snapshots)
    result["above_threshold_at_deadline_count"] = sum(
        item["risk_score_at_or_above_threshold"] for item in snapshots
    )
    result["positive_delta_counts"] = {
        key: sum(item[key] is not None and item[key] > 0 for item in snapshots)
        for key in ("delta_1h_pp", "delta_3h_pp", "delta_6h_pp", "delta_24h_pp")
    }
    return result


def high_demand_recovery_controls(
    features: pd.DataFrame,
    crossings: list[pd.Timestamp],
    scores: np.ndarray,
    threshold: float,
    scoring_end: pd.Timestamp,
) -> list[dict[str, Any]]:
    levels = features["level"].to_numpy(dtype=float)
    pumps = features["pump_frac_now"].to_numpy(dtype=float)
    times = pd.DatetimeIndex(features["time"]).as_unit("ns").asi8
    crossing_ns = np.asarray([crossing.value for crossing in crossings], dtype=np.int64)
    next_crossing_index = np.searchsorted(crossing_ns, times, side="right")
    has_next_crossing = next_crossing_index < len(crossing_ns)
    crossing_within_24h = np.zeros(len(features), dtype=bool)
    crossing_within_24h[has_next_crossing] = (
        crossing_ns[next_crossing_index[has_next_crossing]]
        <= times[has_next_crossing] + pd.Timedelta(hours=24).value
    )
    start = features["time"].ge(SCORING_START).to_numpy()
    end = features["time"].lt(scoring_end).to_numpy()
    candidates = []
    for index in np.flatnonzero(
        start
        & end
        & np.isfinite(levels)
        & (levels > CRITICAL_PCT)
        & (levels <= 35)
        & ~crossing_within_24h
    ):
        future_end = min(index + 96, len(features) - 1)
        future_levels = levels[index + 1 : future_end + 1]
        future_pumps = pumps[index + 1 : future_end + 1]
        if (
            len(future_levels)
            and np.nanmin(future_levels) > CRITICAL_PCT
            and np.nanmax(future_levels) - levels[index] >= 5
            and np.nanmax(future_pumps) > 0
        ):
            candidates.append(index)
    clusters: list[list[int]] = []
    for index in candidates:
        if not clusters or index - clusters[-1][-1] > RECOVERY_CONTROL_GAP_STEPS:
            clusters.append([index])
        else:
            clusters[-1].append(index)
    controls = []
    for cluster in clusters:
        index = min(cluster, key=lambda candidate: levels[candidate])
        row = features.iloc[index]
        future_end = min(index + 96, len(features) - 1)
        future_levels = levels[index + 1 : future_end + 1]
        controls.append(
            {
                "time": row["time"].isoformat(),
                "level_pct": float(levels[index]),
                "delta_1h_pp": _number(row["delta_1h"]),
                "delta_3h_pp": _number(row["delta_3h"]),
                "delta_6h_pp": _number(row["delta_6h"]),
                "delta_24h_pp": _number(row["delta_24h"]),
                "pump_frac_1h": _number(row["pump_frac_1h"]),
                "risk_score": float(scores[index]),
                "risk_score_at_or_above_threshold": bool(scores[index] >= threshold),
                "minimum_level_next_24h_pct": float(np.nanmin(future_levels)),
                "maximum_level_next_24h_pct": float(np.nanmax(future_levels)),
                "level_rise_next_24h_pp": float(np.nanmax(future_levels) - levels[index]),
                "pump_active_next_24h": bool(np.nanmax(pumps[index + 1 : future_end + 1]) > 0),
            }
        )
    return controls


def main() -> None:
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostic report {OUTPUT_PATH}.")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    threshold = float(protocol["candidate"]["risk_score_threshold"])
    if sha256_file(MODEL_PATH) != protocol["candidate"]["model_sha256"]:
        raise ValueError("Frozen candidate model hash does not match the protocol.")
    frozen_evaluator = ROOT / protocol["evaluator"]["path"]
    if sha256_file(frozen_evaluator) != protocol["evaluator"]["sha256"]:
        raise ValueError("Frozen evaluator hash does not match the protocol.")

    params = generation_params(SEED, SCENARIO_DAYS, [26, 7, 7], initial_level_pct=100)
    params["daily_consumption_multiplier"] = 10
    raw, _ = generate_dataset(params, replace(load_tank_config(), nominal_flow_lpm=3))
    raw["ts"] = pd.to_datetime(raw["ts"], utc=True, errors="raise")
    _, _, anomaly_bundle = load_forecasters()
    if anomaly_bundle.profile is None:
        raise ValueError("Serving-cache anomaly bundle has no issue-time profile.")
    features, diagnoses = build_issue_features(raw, profile=anomaly_bundle.profile)
    scores = joblib.load(MODEL_PATH).predict_proba(features[FEATURES])[:, 1]
    quality = quality_mask(features, diagnoses)
    crossings = find_critical_crossings(raw, critical_pct=CRITICAL_PCT)
    stress_result = next(
        item
        for item in results["stress_scenarios"]
        if item["name"] == "functioning_pump_heavy_demand_stress"
    )
    expected_crossings = [pd.Timestamp(value) for value in stress_result["crossings"]]
    if crossings != expected_crossings:
        raise ValueError("Regenerated stress seed crossings differ from the frozen result.")
    scoring_start = pd.Timestamp(stress_result["scoring_start"])
    scoring_end = pd.Timestamp(stress_result["scoring_end_exclusive"])
    traces = []
    for crossing in crossings:
        matches = {}
        for path, metrics in stress_result["paths"].items():
            matches[path] = next(
                item
                for item in metrics["crossings"]
                if item["crossing_time"] == crossing.isoformat()
            )
        traces.append(
            crossing_trace(
                crossing=crossing,
                match_by_path=matches,
                features=features,
                diagnoses=diagnoses,
                scores=scores,
                quality=quality,
                threshold=threshold,
                raw=raw,
                scoring_start=scoring_start,
                scoring_end=scoring_end,
            )
        )
    by_path = {}
    for path in stress_result["paths"]:
        eligible = [item for item in traces if item["scoring_eligible"]]
        outcomes = [item["paths"][path]["outcome"] for item in eligible]
        by_path[path] = {
            "scoring_eligible_crossings": len(eligible),
            "timely": outcomes.count("timely"),
            "late": outcomes.count("late"),
            "no_warning": outcomes.count("no_warning"),
        }
    if by_path["direct_crossing_risk"] != {
        "scoring_eligible_crossings": 35,
        "timely": 26,
        "late": 5,
        "no_warning": 4,
    }:
        raise ValueError("Heavy-demand direct-risk outcome counts changed from the frozen report.")
    deadline_outside_window = [
        trace
        for trace in traces
        if trace["scoring_eligible"] and not trace["deadline_issue_time_in_scored_window"]
    ]
    if len(deadline_outside_window) != 1:
        raise ValueError(
            "Expected one eligible crossing with a deadline beyond the scoring window."
        )
    final_deadline_crossing = deadline_outside_window[0]
    if (
        final_deadline_crossing["paths"]["direct_crossing_risk"]["outcome"] != "timely"
        or pd.Timestamp(
            final_deadline_crossing["paths"]["direct_crossing_risk"]["first_alert_time"]
        )
        >= scoring_end
    ):
        raise ValueError("The out-of-window deadline crossing lacks a qualifying in-window alert.")
    controls = high_demand_recovery_controls(
        features,
        crossings,
        scores,
        threshold,
        scoring_end,
    )
    report = {
        "schema_version": 1,
        "diagnostic_type": "frozen_heavy_demand_stress_deadline_trace",
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "candidate_version": protocol["candidate_version"],
        "candidate_model_sha256": sha256_file(MODEL_PATH),
        "threshold": threshold,
        "threshold_changed": False,
        "fresh_evaluation_performed": False,
        "sealed_data_access": False,
        "production_changes": False,
        "scenario": {
            "seed": SEED,
            "days": SCENARIO_DAYS,
            "initial_level_pct": 100,
            "daily_consumption_multiplier": 10,
            "nominal_pump_flow_lpm": 3,
            "events": "disabled",
            "scoring_start": scoring_start.isoformat(),
            "scoring_end_exclusive": scoring_end.isoformat(),
        },
        "crossing_count_correction": {
            "previous_reported_crossings": len(crossings),
            "crossings_before_scoring_start": sum(
                crossing < scoring_start for crossing in crossings
            ),
            "scoring_eligible_crossings": sum(crossing >= scoring_start for crossing in crossings),
            "eligible_crossings_with_deadline_after_scoring_end": len(deadline_outside_window),
            "deadline_after_scoring_end_note": (
                "The one such crossing had already received a qualifying direct-risk "
                "alert inside the scoring window; its six-hour-deadline feature snapshot "
                "is diagnostic only."
            ),
            "reason": (
                "The earlier follow-up report counted all physical crossings even "
                "though alert decisions were scored only from the day-8 warm-up boundary."
            ),
            "eligible_outcomes_by_path": by_path,
        },
        "direct_risk_groups_at_six_hour_deadline": {
            category: group_summary(traces, category=category, threshold=threshold)
            for category in ("timely", "late", "no_warning")
        },
        "traces": traces,
        "high_demand_recovery_controls": {
            "selection": (
                "Within this same scored seed, select low-level (15,35%] issue times "
                "with no critical crossing in the next 24h, a >=5pp rise and pump "
                "activity in that horizon. Group overlapping times using a >6h gap "
                "and retain the lowest-level time per group."
            ),
            "episodes": controls,
        },
        "interpretation": {
            "deadline_signal": (
                "For all nine in-window risk misses, the frozen model score was below "
                "threshold and data-quality eligibility was true. The 3h level change "
                "was positive in all nine; 1h, 6h, and 24h changes were positive in "
                "8/9 each. The pump was active at eight deadlines. The model was not "
                "being suppressed by sensor quality."
            ),
            "late_warnings": (
                "Five misses received their first direct-risk alert only 4.5-5.83h "
                "after the six-hour deadline. At those first-alert times, 1h changes "
                "were -13.8 to -32.9 pp and 6h changes were -6.8 to -61.7 pp."
            ),
            "no_warning": (
                "Four eligible crossings had no direct-risk alert before crossing; "
                "all four deadline scores were below threshold (0.0021-0.0471) with "
                "valid data quality."
            ),
            "feature_scope": (
                "The frozen candidate already uses 1h, 3h, and 6h net level changes "
                "and 1h/6h rates. A 24h net change is absent, but its values overlap "
                "between warning and miss cases and are not consistently negative "
                "at missed deadlines. No new candidate or threshold change is "
                "justified by this diagnostic alone."
            ),
            "ambiguity": (
                "Three same-seed non-crossing recovery controls reached 16.3-18.1% "
                "and rose by at least 5 pp within 24h, with pump activity; their risk "
                "scores were 0.043-0.128. The small set and mixed level-change signals "
                "do not establish a robust distinguishing feature. This supports an "
                "ambiguity in available early signals, not a causal claim."
            ),
        },
        "source_hashes": {
            "frozen_protocol_sha256": sha256_file(PROTOCOL_PATH),
            "frozen_results_sha256": sha256_file(RESULTS_PATH),
            "diagnostic_evaluator_sha256": sha256_file(Path(__file__).resolve()),
        },
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(OUTPUT_PATH),
                "crossings": report["crossing_count_correction"],
                "deadline_groups": report["direct_risk_groups_at_six_hour_deadline"],
                "recovery_control_count": len(controls),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
