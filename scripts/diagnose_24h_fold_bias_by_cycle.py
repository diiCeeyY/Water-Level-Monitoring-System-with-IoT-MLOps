"""Diagnose incumbent 24h forecast bias by future pump cycle on a frozen run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from wlm.data.generator import generate_dataset_with_water_balance
from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
from wlm.models.bundle import ForecastBundle
from wlm.tank import load_tank_config

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = (
    ROOT / "reports" / "success" / "19_development_24h_pump_response_protocol_20261210.json"
)
COMPARISON_PATH = (
    ROOT / "reports" / "success" / "20_development_24h_pump_response_comparison_20261210.json"
)
OUTPUT_PATH = (
    ROOT / "reports" / "success" / "21_development_24h_fold_bias_cycle_diagnostic_20261210.json"
)
HISTORICAL_PATH = ROOT / "data" / "raw" / "historical_90d.parquet"
INCUMBENT_DIR = ROOT / "models" / "serving_cache" / "wlm-forecast-24h"
PARAMS_PATH = ROOT / "params.yaml"
TANK_PATH = ROOT / "config" / "tank.yaml"
HORIZON = pd.Timedelta(hours=24)
HORIZON_COL = "target_level_24h"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_scenario(
    protocol: dict[str, Any],
    historical: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    generation = protocol["evaluation"]["data_generation"]
    config = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8"))
    params = dict(config["generator"])
    params.update(
        {
            "seed": int(generation["scenario_seed"]),
            "start_time": generation["start_time"],
            "days": int(generation["days"]),
            "event_catalogue": {},
            "split": {
                "names": ["evaluation"],
                "days": [int(generation["days"])],
            },
        }
    )
    valid = historical.loc[
        historical["sensor_ok"].fillna(False).astype(bool)
        & pd.to_numeric(historical["level_pct"], errors="coerce").between(0, 100)
    ]
    if valid.empty:
        raise ValueError("The historical baseline has no valid initial level.")
    params["initial_level_pct"] = float(valid.iloc[-1]["level_pct"])

    generated, events, water_balance = generate_dataset_with_water_balance(
        params,
        load_tank_config(TANK_PATH),
    )
    if not events.empty:
        raise ValueError("The frozen scenario unexpectedly contains injected events.")
    generated["ts"] = pd.to_datetime(generated["ts"], utc=True, errors="raise")
    water_balance["time"] = pd.to_datetime(water_balance["time"], utc=True, errors="raise")
    scenario_start = pd.Timestamp(generation["start_time"]).tz_convert("UTC")
    if generated["ts"].min() != scenario_start:
        raise ValueError("Generated scenario start differs from the frozen protocol.")
    canonical = generated.assign(ts=generated["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    canonical_csv = canonical.sort_values(["device_id", "ts"], kind="stable").to_csv(
        index=False,
        lineterminator="\n",
    )
    metadata = {
        "scenario_seed": int(generation["scenario_seed"]),
        "start_time": scenario_start.isoformat(),
        "days": int(generation["days"]),
        "initial_level_pct": params["initial_level_pct"],
        "measurement_rows": len(generated),
        "events": len(events),
        "measurements_sha256": hashlib.sha256(canonical_csv.encode("utf-8")).hexdigest(),
    }
    expected = json.loads(COMPARISON_PATH.read_text(encoding="utf-8"))["scenario"]
    if metadata["measurements_sha256"] != expected["measurements_sha256"]:
        raise ValueError("Regenerated measurements do not match the already-scored scenario.")
    if metadata["measurement_rows"] != expected["measurement_rows"]:
        raise ValueError("Regenerated measurement count differs from the prior report.")
    return generated, water_balance, metadata


def build_pump_cycles(water_balance: pd.DataFrame, capacity_l: float) -> list[dict[str, Any]]:
    pump = water_balance["pump_on"].to_numpy(dtype=bool)
    starts = np.flatnonzero(pump & ~np.r_[False, pump[:-1]])
    ends = np.flatnonzero(~pump & np.r_[False, pump[:-1]])
    times = pd.DatetimeIndex(water_balance["time"])
    interval = pd.Timedelta(minutes=1)
    cycles = []
    for cycle_number, start in enumerate(starts, start=1):
        later_ends = ends[ends > start]
        end = int(later_ends[0]) if len(later_ends) else len(pump)
        rows = water_balance.iloc[start:end]
        local_start = times[start].tz_convert("Africa/Casablanca")
        cycles.append(
            {
                "cycle_id": f"pump-{cycle_number:03d}",
                "start_index": int(start),
                "end_index": int(end),
                "start_time": times[start],
                "end_time": times[end] if end < len(times) else times[-1] + interval,
                "start_hour_local": float(local_start.hour + local_start.minute / 60),
                "start_level_pct": float(rows.iloc[0]["volume_before_l"] / capacity_l * 100),
                "duration_h": float((end - start) * interval.total_seconds() / 3600),
                "pumped_l": float(rows["pump_inflow_l"].sum()),
                "consumption_l": float(rows["consumption_l"].sum()),
                "leak_l": float(rows["leak_l"].sum()),
            }
        )
    return cycles


def horizon_sums(
    issue_times: pd.DatetimeIndex,
    water_balance: pd.DataFrame,
) -> dict[str, np.ndarray]:
    water_times = pd.DatetimeIndex(water_balance["time"]).asi8
    starts = np.searchsorted(water_times, issue_times.asi8, side="left")
    ends = np.searchsorted(water_times, (issue_times + HORIZON).asi8, side="left")
    sums = {}
    for source, output in (
        ("pump_inflow_l", "pumped_l"),
        ("consumption_l", "consumption_l"),
        ("leak_l", "leak_l"),
    ):
        values = water_balance[source].to_numpy(dtype=float)
        prefix = np.r_[0.0, np.cumsum(values)]
        sums[output] = prefix[ends] - prefix[starts]
    return sums


def make_group_rows(
    *,
    fold: dict[str, Any],
    fold_frame: pd.DataFrame,
    cycles: list[dict[str, Any]],
    horizon_volumes: dict[str, np.ndarray],
    fold_count: int,
) -> list[dict[str, Any]]:
    issue_times = pd.DatetimeIndex(fold_frame["time"])
    group_ids: list[str] = []
    cycle_by_id = {cycle["cycle_id"]: cycle for cycle in cycles}
    for issue_time in issue_times:
        horizon_end = issue_time + HORIZON
        matching = [
            cycle
            for cycle in cycles
            if cycle["end_time"] > issue_time and cycle["start_time"] < horizon_end
        ]
        if matching:
            group_ids.append(matching[0]["cycle_id"])
        else:
            group_ids.append(f"no-cycle-{issue_time.strftime('%Y%m%d')}")

    work = fold_frame.copy()
    work["diagnostic_group"] = group_ids
    for name, values in horizon_volumes.items():
        work[name] = values
    output = []
    for group_id, group in work.groupby("diagnostic_group", sort=True):
        no_cycle = group_id.startswith("no-cycle-")
        cycle = None if no_cycle else cycle_by_id[group_id]
        errors = group["signed_error_pp"].to_numpy(dtype=float)
        local_issue_times = pd.DatetimeIndex(group["time"]).tz_convert("Africa/Casablanca")
        row = {
            "fold": int(fold["fold"]),
            "group_id": group_id,
            "group_type": "no_pump_cycle_in_horizon_by_UTC_day" if no_cycle else "pump_cycle",
            "forecast_origins": int(len(group)),
            "issue_start": group["time"].min().isoformat(),
            "issue_end": group["time"].max().isoformat(),
            "mean_issue_hour_local": float(
                np.mean(local_issue_times.hour + local_issue_times.minute / 60)
            ),
            "mean_issue_level_pct": float(group["level"].mean()),
            "pump_on_at_issue_pct": float(group["pump_frac_now"].gt(0).mean() * 100),
            "mean_signed_error_pp": float(errors.mean()),
            "signed_error_sum_pp_origin": float(errors.sum()),
            "contribution_to_fold_bias_pp": float(errors.sum() / fold_count),
            "mean_horizon_pumped_l": float(group["pumped_l"].mean()),
            "mean_horizon_consumption_l": float(group["consumption_l"].mean()),
            "mean_horizon_leak_l": float(group["leak_l"].mean()),
        }
        if cycle is not None:
            row.update(
                {
                    "pump_cycle_start": cycle["start_time"].isoformat(),
                    "pump_cycle_end": cycle["end_time"].isoformat(),
                    "pump_cycle_start_hour_local": cycle["start_hour_local"],
                    "pump_cycle_start_level_pct": cycle["start_level_pct"],
                    "pump_cycle_duration_h": cycle["duration_h"],
                    "pump_cycle_pumped_l": cycle["pumped_l"],
                    "pump_cycle_consumption_l": cycle["consumption_l"],
                    "pump_cycle_leak_l": cycle["leak_l"],
                }
            )
        else:
            row.update(
                {
                    "pump_cycle_start": None,
                    "pump_cycle_end": None,
                    "pump_cycle_start_hour_local": None,
                    "pump_cycle_start_level_pct": None,
                    "pump_cycle_duration_h": None,
                    "pump_cycle_pumped_l": None,
                    "pump_cycle_consumption_l": None,
                    "pump_cycle_leak_l": None,
                }
            )
        output.append(row)
    return output


def main() -> None:
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostic report {OUTPUT_PATH}.")
    protocol_bytes = PROTOCOL_PATH.read_bytes()
    protocol = json.loads(protocol_bytes)
    prior = json.loads(COMPARISON_PATH.read_text(encoding="utf-8"))
    incumbent_sha = protocol["incumbent"]["artifact_sha256"]
    if sha256_file(HISTORICAL_PATH) != protocol["training"]["data_sha256"]:
        raise ValueError("Historical baseline hash differs from the frozen protocol.")
    if sha256_file(INCUMBENT_DIR / "model.joblib") != incumbent_sha:
        raise ValueError("Incumbent model hash differs from the frozen protocol.")

    incumbent = ForecastBundle.load(INCUMBENT_DIR)
    if (
        incumbent.model_name != protocol["incumbent"]["model_name"]
        or incumbent.horizon != "24h"
        or incumbent.feature_set_hash != protocol["incumbent"]["feature_set_sha256_prefix"]
    ):
        raise ValueError("The serving-cache bundle does not match the frozen incumbent.")

    historical = pd.read_parquet(HISTORICAL_PATH)
    scenario, water_balance, scenario_metadata = generate_scenario(protocol, historical)
    combined_raw = pd.concat([historical, scenario], ignore_index=True)
    combined_raw["ts"] = pd.to_datetime(combined_raw["ts"], utc=True, errors="raise")
    if combined_raw["ts"].duplicated().any():
        raise ValueError("Historical and reconstructed scenario timestamps overlap.")
    features = build_forecasting_features(
        resample_to_grid(combined_raw),
        profile=incumbent.profile,
    )
    predictions = incumbent.predict(features)
    cycles = build_pump_cycles(water_balance, load_tank_config(TANK_PATH).capacity_l)
    fold_reports = []
    all_groups = []
    for fold in protocol["evaluation"]["issue_time_folds"]:
        start = pd.Timestamp(fold["start"])
        end = pd.Timestamp(fold["end_exclusive"])
        selected = (
            features["time"].ge(start)
            & features["time"].lt(end)
            & features[HORIZON_COL].notna()
            & np.isfinite(predictions)
        )
        frame = features.loc[selected].copy()
        positions = np.flatnonzero(selected.to_numpy())
        frame["prediction_pct"] = predictions[positions]
        frame["signed_error_pp"] = frame["prediction_pct"].to_numpy(dtype=float) - frame[
            HORIZON_COL
        ].to_numpy(dtype=float)
        if frame.empty:
            raise ValueError(f"Fold {fold['fold']} has no eligible forecast origins.")

        flow_totals = horizon_sums(
            pd.DatetimeIndex(frame["time"]),
            water_balance,
        )
        fold_groups = make_group_rows(
            fold=fold,
            fold_frame=frame,
            cycles=cycles,
            horizon_volumes=flow_totals,
            fold_count=len(frame),
        )
        overall_bias = float(frame["signed_error_pp"].mean())
        expected_fold = next(item for item in prior["folds"] if item["fold"] == fold["fold"])
        expected_bias = float(expected_fold["models"]["incumbent"]["signed_bias_pp"])
        expected_n = int(expected_fold["models"]["incumbent"]["n"])
        if len(frame) != expected_n or not np.isclose(overall_bias, expected_bias, atol=1e-8):
            raise ValueError(f"Incumbent reproduction differs from prior fold {fold['fold']}.")
        if sum(group["forecast_origins"] for group in fold_groups) != len(frame):
            raise ValueError(f"Cycle assignment lost or duplicated origins in fold {fold['fold']}.")

        fold_reports.append(
            {
                "fold": int(fold["fold"]),
                "start": start.isoformat(),
                "end_exclusive": end.isoformat(),
                "forecast_origins": int(len(frame)),
                "incumbent_signed_bias_pp": overall_bias,
                "group_count": len(fold_groups),
            }
        )
        all_groups.extend(fold_groups)

    unclipped = (
        water_balance["volume_before_l"]
        + water_balance["pump_inflow_l"]
        - water_balance["consumption_l"]
        - water_balance["leak_l"]
    )
    expected_after = np.clip(unclipped, 0, load_tank_config(TANK_PATH).capacity_l)
    if not np.allclose(water_balance["volume_after_l"], expected_after, rtol=0, atol=1e-9):
        raise ValueError("Water-balance trace does not reconcile with the simulator.")
    report = {
        "schema_version": 1,
        "diagnostic_type": "retrospective_incumbent_24h_fold_bias_by_future_pump_cycle",
        "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "purpose": (
            "Explain fold-to-fold bias using the already-scored synthetic continuation; "
            "not fresh validation."
        ),
        "frozen_model_changed": False,
        "candidate_trained": False,
        "warning_benchmark_changed": False,
        "sealed_data_access": False,
        "mlflow_logging_enabled": False,
        "grouping": {
            "definition": (
                "Assign each eligible forecast origin once to the first actual pump-on cycle "
                "intersecting its next 24-hour horizon. Origins with no intersecting cycle are "
                "grouped by UTC issue day. Adjacent origins have overlapping horizons."
            ),
            "contribution_to_fold_bias_pp": (
                "Group signed-error sum divided by all eligible origins in that fold; group "
                "contributions sum to the fold's mean signed error."
            ),
        },
        "scenario": scenario_metadata,
        "water_balance": {
            "simulator_steps": int(len(water_balance)),
            "pump_cycles": len(cycles),
            "pump_inflow_total_l": float(water_balance["pump_inflow_l"].sum()),
            "consumption_total_l": float(water_balance["consumption_l"].sum()),
            "leak_total_l": float(water_balance["leak_l"].sum()),
            "max_abs_balance_residual_l": float(
                np.max(np.abs(water_balance["volume_after_l"] - expected_after))
            ),
        },
        "folds": fold_reports,
        "groups": all_groups,
        "source_hashes": {
            "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
            "prior_comparison_sha256": sha256_file(COMPARISON_PATH),
            "historical_data_sha256": sha256_file(HISTORICAL_PATH),
            "incumbent_model_sha256": sha256_file(INCUMBENT_DIR / "model.joblib"),
            "generator_source_sha256": sha256_file(ROOT / "src" / "wlm" / "data" / "generator.py"),
            "diagnostic_script_sha256": sha256_file(Path(__file__).resolve()),
        },
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(OUTPUT_PATH),
                "scenario": scenario_metadata,
                "folds": fold_reports,
                "groups": [
                    {
                        "fold": group["fold"],
                        "group_id": group["group_id"],
                        "forecast_origins": group["forecast_origins"],
                        "mean_signed_error_pp": group["mean_signed_error_pp"],
                        "contribution_to_fold_bias_pp": group["contribution_to_fold_bias_pp"],
                    }
                    for group in all_groups
                ],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
