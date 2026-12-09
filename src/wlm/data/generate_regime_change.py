"""Generate a baseline-plus-regime-change telemetry dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from wlm.data.generator import generate_dataset
from wlm.tank import TankConfig, load_tank_config


def build_regime_change_dataset(
    baseline: pd.DataFrame,
    config: dict[str, Any],
    *,
    days: int = 21,
    consumption_multiplier: float = 1.5,
    morning_shift_hours: float = 1.5,
    evening_peak_multiplier: float = 1.3,
    night_usage_share: float = 0.04,
    tank: TankConfig | None = None,
    scenario_start_time: str | None = None,
    initial_level_pct: float | None = None,
    initial_seq: int | None = None,
    scenario_only: bool = False,
) -> pd.DataFrame:
    """Append a deterministic changed-consumption segment to baseline telemetry."""
    required = {"ts", "seq", "device_id", "level_pct"}
    missing = required.difference(baseline.columns)
    if missing:
        raise ValueError(f"baseline is missing required columns: {', '.join(sorted(missing))}")
    if baseline.empty or days <= 0:
        raise ValueError("baseline must not be empty and days must be positive")
    if (
        consumption_multiplier <= 0
        or morning_shift_hours < 0
        or evening_peak_multiplier <= 0
        or not 0 <= night_usage_share < 1
        or (initial_level_pct is not None and not 0 <= initial_level_pct <= 100)
        or (initial_seq is not None and initial_seq < 0)
    ):
        raise ValueError("regime-change parameters are outside their valid ranges")
    if scenario_only and scenario_start_time is None:
        raise ValueError("scenario_start_time is required when scenario_only is true")

    frame = baseline.copy()
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True, errors="raise")
    frame["seq"] = pd.to_numeric(frame["seq"], errors="raise").astype("int64")
    if frame["ts"].duplicated().any() or not frame["ts"].is_monotonic_increasing:
        raise ValueError("baseline timestamps must be unique and increasing")
    if frame["device_id"].nunique() != 1:
        raise ValueError("baseline must contain exactly one device")

    generator_params = config.get("generator")
    if not isinstance(generator_params, dict):
        raise ValueError("params file must contain a generator mapping")
    base_start = pd.Timestamp(generator_params["start_time"])
    if base_start.tzinfo is None:
        raise ValueError("generator.start_time must include a timezone")
    base_end = base_start.tz_convert("UTC") + pd.Timedelta(days=int(generator_params["days"]))
    if frame["ts"].max() >= base_end:
        raise ValueError("baseline contains rows at or beyond the configured end time")
    if frame["ts"].min() < base_start.tz_convert("UTC"):
        raise ValueError("baseline begins before the configured start time")
    if scenario_start_time is not None:
        target_start = pd.Timestamp(scenario_start_time)
        if target_start.tzinfo is None:
            raise ValueError("scenario_start_time must include a timezone")
        shift = target_start.tz_convert("UTC") - base_end
        frame["ts"] += shift
        base_start += shift
        base_end += shift

    latest_level = frame["level_pct"].dropna()
    if latest_level.empty:
        raise ValueError("baseline contains no valid water-level readings")

    segment_params = dict(generator_params)
    segment_params.update(
        {
            "seed": int(segment_params["seed"]) + 1,
            "start_time": base_end.isoformat().replace("+00:00", "Z"),
            "days": days,
            "initial_level_pct": (
                float(initial_level_pct)
                if initial_level_pct is not None
                else float(latest_level.iloc[-1])
            ),
            "daily_consumption_multiplier": consumption_multiplier,
            "morning_peak_shift_hours": morning_shift_hours,
            "evening_peak_multiplier": evening_peak_multiplier,
            "night_usage_share": night_usage_share,
            "event_catalogue": {},
            "network_gap_count": int(segment_params.get("network_gap_count", 0)),
        }
    )
    segment_params["split"] = {"names": ["regime_change"], "days": [days]}

    tank_config = tank or load_tank_config()
    if frame["device_id"].iloc[0] != tank_config.device_id:
        raise ValueError("baseline device_id does not match the tank configuration")
    segment, _ = generate_dataset(segment_params, tank_config)
    seq_start = initial_seq if initial_seq is not None else int(frame["seq"].max()) + 1
    segment["seq"] += seq_start
    segment["ts"] = pd.to_datetime(segment["ts"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    if scenario_only:
        return segment.reset_index(drop=True)

    combined = pd.concat([frame, segment], ignore_index=True)
    combined["ts"] = pd.to_datetime(combined["ts"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    if combined["ts"].duplicated().any():
        raise ValueError("generated regime-change telemetry overlaps baseline timestamps")
    timestamps = pd.to_datetime(combined["ts"], utc=True)
    if (timestamps.diff().dropna() <= pd.Timedelta(0)).any():
        raise ValueError("generated telemetry timestamps must remain increasing")
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("data/raw/historical_90d.parquet"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--out", type=Path, default=Path("data/raw/regime_change_21d.parquet"))
    parser.add_argument("--days", type=int, default=21)
    parser.add_argument("--consumption-multiplier", type=float, default=2.5)
    parser.add_argument("--morning-shift-hours", type=float, default=1.5)
    parser.add_argument("--evening-peak-multiplier", type=float, default=1.3)
    parser.add_argument("--night-usage-share", type=float, default=0.04)
    parser.add_argument("--scenario-start", help="Timezone-aware start for the changed segment")
    parser.add_argument("--initial-level-pct", type=float)
    parser.add_argument("--initial-seq", type=int)
    parser.add_argument(
        "--scenario-only",
        action="store_true",
        help="Write only the changed segment for replay after already-loaded history",
    )
    args = parser.parse_args()

    with args.params.open(encoding="utf-8") as file:
        config: dict[str, Any] = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("params file must contain a mapping")
    baseline = pd.read_parquet(args.baseline)
    combined = build_regime_change_dataset(
        baseline,
        config,
        days=args.days,
        consumption_multiplier=args.consumption_multiplier,
        morning_shift_hours=args.morning_shift_hours,
        evening_peak_multiplier=args.evening_peak_multiplier,
        night_usage_share=args.night_usage_share,
        tank=load_tank_config(Path("config/tank.yaml")),
        scenario_start_time=args.scenario_start,
        initial_level_pct=args.initial_level_pct,
        initial_seq=args.initial_seq,
        scenario_only=args.scenario_only,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(args.out, index=False)
    print(
        f"Wrote {len(combined):,} rows to {args.out}; "
        f"regime change: ×{args.consumption_multiplier:g} consumption, "
        f"+{args.morning_shift_hours:g}h morning shift, "
        f"×{args.evening_peak_multiplier:g} evening peak, "
        f"{args.night_usage_share:.0%} added night share."
    )


if __name__ == "__main__":
    main()
