"""Run Evidently on the first post-shift week using a v1 training reference."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from evidently import Report
from evidently.presets import DataDriftPreset

from wlm.data.generate_regime_change import build_regime_change_dataset
from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
from wlm.models.bundle import ForecastBundle
from wlm.monitoring.drift import DRIFT_FEATURES, parse_result
from wlm.training.split import apply_split, load_split_boundaries

SCENARIO_DAYS = 21
GENERATOR_SEED = 20261240
CONSUMPTION_MULTIPLIER = 2.5
MORNING_SHIFT_HOURS = 1.5
EVENING_PEAK_MULTIPLIER = 1.3
NIGHT_USAGE_SHARE = 0.04
DRIFT_WINDOW_DAYS = 7


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_check(
    *,
    baseline_path: Path,
    params_path: Path,
    bundle_path: Path,
    html_output: Path,
    json_output: Path,
) -> dict[str, Any]:
    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    if not isinstance(params, dict) or not isinstance(params.get("generator"), dict):
        raise ValueError("Parameters file must define a generator mapping.")
    params["generator"]["seed"] = GENERATOR_SEED

    bundle = ForecastBundle.load(bundle_path)
    if bundle.horizon != "6h" or bundle.reference_features is None:
        raise ValueError("The v1 6h bundle must include its training reference features.")
    bundle_metadata = json.loads((bundle_path / "metadata.json").read_text(encoding="utf-8"))

    baseline = pd.read_parquet(baseline_path)
    baseline_grid = resample_to_grid(baseline)
    baseline_features = build_forecasting_features(baseline_grid, profile=bundle.profile)
    boundaries = load_split_boundaries(params_path)
    train_features, _, _ = apply_split(
        baseline_features,
        boundaries,
        horizon_col="target_level_6h",
    )
    reference = train_features.loc[:, list(DRIFT_FEATURES)].reset_index(drop=True)
    stored_reference = bundle.reference_features.loc[:, list(DRIFT_FEATURES)].reset_index(drop=True)
    if reference.shape != stored_reference.shape or not np.allclose(
        reference.to_numpy(dtype=float),
        stored_reference.to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    ):
        raise ValueError("Reconstructed training rows do not match the v1 stored reference.")

    measurements = build_regime_change_dataset(
        baseline,
        params,
        days=SCENARIO_DAYS,
        consumption_multiplier=CONSUMPTION_MULTIPLIER,
        morning_shift_hours=MORNING_SHIFT_HOURS,
        evening_peak_multiplier=EVENING_PEAK_MULTIPLIER,
        night_usage_share=NIGHT_USAGE_SHARE,
    )
    scenario_start = pd.Timestamp(params["generator"]["start_time"]).tz_convert("UTC")
    scenario_start += pd.Timedelta(days=int(params["generator"]["days"]))
    comparison_end = scenario_start + pd.Timedelta(days=DRIFT_WINDOW_DAYS)
    features = build_forecasting_features(
        resample_to_grid(measurements),
        profile=bundle.profile,
    )
    current_mask = (
        features["time"].gt(scenario_start)
        & features["time"].le(comparison_end)
        & features["level"].notna()
    )
    current = features.loc[current_mask, list(DRIFT_FEATURES)].reset_index(drop=True)
    if current.empty:
        raise ValueError("The selected post-shift comparison window has no feature rows.")

    snapshot = Report([DataDriftPreset()]).run(current, reference)
    evidently_result = snapshot.dict()
    drift = parse_result(evidently_result)
    feature_results = [asdict(item) for item in drift.feature_results]
    flagged = [item.feature for item in drift.feature_results if item.drift_detected]

    reference_end_exclusive = boundaries.val_start
    report = {
        "experiment": "evidently_drift_on_first_post_shift_week",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "bundle_path": str(bundle_path),
            "model_name": bundle.model_name,
            "version": bundle_metadata.get("version"),
            "model_sha256": _sha256(bundle_path / "model.joblib"),
            "reference_feature_rows": len(reference),
            "reference_matches_stored_bundle": True,
        },
        "scenario": {
            "simulated_consumption_shift_at": scenario_start.isoformat(),
            "scenario_end_exclusive": (
                scenario_start + pd.Timedelta(days=SCENARIO_DAYS)
            ).isoformat(),
            "consumption_multiplier": CONSUMPTION_MULTIPLIER,
            "morning_shift_hours": MORNING_SHIFT_HOURS,
            "evening_peak_multiplier": EVENING_PEAK_MULTIPLIER,
            "night_usage_share": NIGHT_USAGE_SHARE,
        },
        "windows": {
            "reference": {
                "source": (
                    "stored training features, verified against the reconstructed "
                    "chronological train split"
                ),
                "start_inclusive": boundaries.train_start.isoformat(),
                "end_exclusive": reference_end_exclusive.isoformat(),
                "target_purge_hours": 0,
                "rows": len(reference),
            },
            "comparison": {
                "source": "simulated telemetry after the consumption shift",
                "start_exclusive": scenario_start.isoformat(),
                "end_inclusive": comparison_end.isoformat(),
                "window_days": DRIFT_WINDOW_DAYS,
                "first_feature_time": features.loc[current_mask, "time"].min().isoformat(),
                "last_feature_time": features.loc[current_mask, "time"].max().isoformat(),
                "rows": len(current),
            },
        },
        "result": {
            "drift_share": drift.drift_share,
            "drifted_features": drift.n_drifted,
            "tested_features": drift.n_tested,
            "dataset_drift_threshold": 0.5,
            "dataset_drift_detected": drift.drift_share >= 0.5,
            "flagged_features": flagged,
            "feature_results": feature_results,
        },
        "evidently_html": html_output.name,
    }

    html_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_output))
    json_output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("data/raw/historical_90d.parquet"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--bundle", type=Path, default=Path("models/wlm-forecast-6h"))
    parser.add_argument(
        "--html-out",
        type=Path,
        default=Path("reports/success/28_evidently_drift_after_shift_20261211.html"),
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("reports/success/28_evidently_drift_after_shift_20261211.json"),
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run_check(
                baseline_path=args.baseline,
                params_path=args.params,
                bundle_path=args.bundle,
                html_output=args.html_out,
                json_output=args.json_out,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
