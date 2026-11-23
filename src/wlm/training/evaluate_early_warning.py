"""Offline early-warning simulation and lead-time evaluation (PROJECT_GUIDE.md §13.8).

Evaluates Success Criterion 5:
  - Critical-crossing event: first timestamp where true water level <= critical_pct (15%)
    after >= 6 hours above it (filtering sensor fault dropouts).
  - Lead time = t_cross - t_first_alert, where t_first_alert is the earliest
    LEVEL_LOW_PREDICTED, AUTONOMY_LOW, or PUMP_NO_FLOW in [t_cross - 48h, t_cross].
  - Success target: lead time >= 6h for every crossing (and >= 90% across dataset).
  - False alarms: alerts outside any crossing window within 48h.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from wlm.features.forecasting import build_forecasting_features, fit_consumption_profile
from wlm.features.grid import resample_to_grid
from wlm.models.autonomy import compute_all_autonomy
from wlm.models.rules import DIAGNOSIS_PUMP_NO_FLOW, diagnose_dataframe
from wlm.training.split import load_split_boundaries

logger = logging.getLogger(__name__)


def find_critical_crossings(
    raw: pd.DataFrame,
    critical_pct: float = 15.0,
    min_above_hours: float = 6.0,
) -> list[pd.Timestamp]:
    """Identify real physical critical crossing events (filtering out sensor dropouts)."""
    df = raw.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)

    # Exclude invalid sensor readings (dropouts/spikes)
    valid = df["sensor_ok"].fillna(True) & df["level_pct"].between(0.5, 100.0)
    df = df[valid].reset_index(drop=True)

    crossings: list[pd.Timestamp] = []
    time_above_start: pd.Timestamp | None = None

    for row in df.itertuples(index=False):
        t = row.ts
        lvl = row.level_pct

        if lvl > critical_pct:
            if time_above_start is None:
                time_above_start = t
        else:
            if time_above_start is not None:
                if (t - time_above_start).total_seconds() >= min_above_hours * 3600:
                    crossings.append(t)
                time_above_start = None

    return crossings


def simulate_early_warnings(
    raw_path: str | Path = "data/raw/historical_90d.parquet",
    params_path: str | Path = "params.yaml",
    *,
    critical_pct: float = 15.0,
    autonomy_warn_hours: float = 12.0,
) -> dict[str, Any]:
    """Run offline early warning simulation across the 90-day timeline."""
    raw = pd.read_parquet(raw_path)
    grid = resample_to_grid(raw)
    boundaries = load_split_boundaries(params_path)

    profile = fit_consumption_profile(grid, train_end=boundaries.val_start)
    features = build_forecasting_features(grid, profile=profile)

    # Ensure volume_l is present in features
    if "volume_l" not in features.columns:
        vol_map = grid.set_index("time")["volume_l"].to_dict()
        features["volume_l"] = features["time"].map(vol_map)

    # Ground truth crossings
    crossings = find_critical_crossings(raw, critical_pct=critical_pct)
    logger.info("Found %d physical critical crossings", len(crossings))

    # Evaluate early warning alerts on each grid step
    # Alerts can be triggered by:
    # 1. PUMP_NO_FLOW rule (escalated supply failure)
    # 2. A3: forecast predicts crossing within 24h
    # 3. A2: profile autonomy <= 12h and level is low
    diags = diagnose_dataframe(features)

    alerts: list[dict[str, Any]] = []

    for i, row in features.iterrows():
        t = pd.to_datetime(row["time"], utc=True)
        lvl = float(row["level"])
        vol = float(row.get("volume_l", lvl * 11.78))
        outflow = float(row.get("outflow_lph_1h", 18.0))

        # Expected drain profile for f6 and f24
        exp_drain_6h = float(row.get("expected_outflow_next6h_L", 100.0)) / 11.78
        exp_drain_24h = float(row.get("expected_outflow_next24h_L", 400.0)) / 11.78
        f6 = lvl - exp_drain_6h
        f24 = lvl - exp_drain_24h

        # Compute autonomy
        auto = compute_all_autonomy(
            level_now=lvl,
            volume_l_now=vol,
            as_of=t,
            recent_outflow_lph=outflow,
            f6=f6,
            f24=f24,
            profile=profile,
            critical_pct=critical_pct,
        )

        alert_type = None
        if diags.iloc[i] == DIAGNOSIS_PUMP_NO_FLOW:
            alert_type = "PUMP_NO_FLOW"
        elif auto.a3_forecast_eta_hours is not None and auto.a3_forecast_eta_hours <= 24.0:
            alert_type = "LEVEL_LOW_PREDICTED"
        elif auto.a2_profile_hours <= autonomy_warn_hours and lvl <= 35.0:
            alert_type = "AUTONOMY_LOW"

        if alert_type is not None:
            alerts.append({"time": t, "alert_type": alert_type, "level": lvl})

    alerts_df = pd.DataFrame(alerts)
    logger.info("Generated %d early warning alert steps", len(alerts_df))

    # Evaluate lead times for each crossing
    crossing_results = []
    success_count = 0

    for c_time in crossings:
        # Look for earliest alert in [c_time - 48h, c_time]
        window_start = c_time - pd.Timedelta(hours=48)
        if not alerts_df.empty:
            matches = alerts_df.loc[
                alerts_df["time"].ge(window_start) & alerts_df["time"].le(c_time)
            ]
        else:
            matches = pd.DataFrame()

        if not matches.empty:
            t_first = matches["time"].min()
            lead_time_hours = (c_time - t_first).total_seconds() / 3600.0
            first_alert_type = matches.loc[matches["time"] == t_first, "alert_type"].iloc[0]
            passed = lead_time_hours >= 6.0
        else:
            t_first = None
            lead_time_hours = 0.0
            first_alert_type = "NONE"
            passed = False

        if passed:
            success_count += 1

        crossing_results.append(
            {
                "crossing_time": c_time.isoformat(),
                "first_alert_time": t_first.isoformat() if t_first is not None else None,
                "first_alert_type": first_alert_type,
                "lead_time_hours": round(lead_time_hours, 2),
                "meets_target": passed,
            }
        )

    success_rate = (success_count / len(crossings)) if crossings else 1.0

    # Calculate false alarm episodes (alerts outside crossing windows grouped by 6h gap)
    total_weeks = 90.0 / 7.0
    in_crossing_window = (
        pd.Series(False, index=alerts_df.index) if not alerts_df.empty else pd.Series(dtype=bool)
    )
    for c_time in crossings:
        w_start = c_time - pd.Timedelta(hours=48)
        w_end = c_time + pd.Timedelta(hours=12)
        in_crossing_window |= (alerts_df["time"] >= w_start) & (alerts_df["time"] <= w_end)

    false_alarm_steps = alerts_df[~in_crossing_window] if not alerts_df.empty else pd.DataFrame()
    # Group consecutive steps into distinct alarm episodes
    if not false_alarm_steps.empty:
        step_gaps = false_alarm_steps["time"].diff().dt.total_seconds().gt(6 * 3600)
        n_false_alarm_episodes = int(step_gaps.cumsum().nunique())
    else:
        n_false_alarm_episodes = 0

    false_alarms_per_week = round(n_false_alarm_episodes / total_weeks, 2)

    report = {
        "success_criterion_5_passed": bool(success_rate >= 0.90),
        "overall_success_rate": round(success_rate * 100, 1),
        "total_critical_crossings": len(crossings),
        "successful_early_warnings": success_count,
        "target_lead_time_hours": 6.0,
        "false_alarm_episodes": n_false_alarm_episodes,
        "false_alarms_per_week": false_alarms_per_week,
        "crossings": crossing_results,
    }

    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "early_warning.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("Saved early warning report to %s", out_path)
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run early warning simulation")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    parser.add_argument(
        "--data", default="data/raw/historical_90d.parquet", help="Path to raw parquet"
    )
    args = parser.parse_args()

    report = simulate_early_warnings(args.data, args.params)

    print("\n" + "=" * 60)
    print("EARLY WARNING SIMULATION REPORT (Criterion 5)")
    print("=" * 60)
    print(f"Criterion 5 Status:       {'PASS' if report['success_criterion_5_passed'] else 'FAIL'}")
    print(f"Overall Success Rate:     {report['overall_success_rate']}%")
    success_count = report["successful_early_warnings"]
    total_count = report["total_critical_crossings"]
    print(f"Successful Lead Times:    {success_count} / {total_count}")
    print("\nCritical Crossings & Lead Times (Target >= 6h):")
    for c in report["crossings"]:
        status = "PASS" if c["meets_target"] else "FAIL"
        c_time = c["crossing_time"][:16]
        lt = c["lead_time_hours"]
        alert = c["first_alert_type"]
        print(f"  - [{status}] Crossing at {c_time} | Lead Time: {lt:5.1f}h (via {alert})")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
