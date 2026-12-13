"""Promotion gates for forecast and anomaly model challengers."""

from __future__ import annotations

import argparse
import logging
import math
import os
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GateDecision:
    """Result of a model promotion evaluation."""

    promoted: bool
    reasons: list[str]
    metrics_summary: dict[str, Any]


def evaluate_forecast_gate(
    challenger_metrics: dict[str, float],
    persistence_metrics: dict[str, float],
    champion_metrics: dict[str, float] | None = None,
    *,
    feature_hash_match: bool = True,
    smoke_test_passed: bool = True,
    max_abs_bias: float = 2.0,
    max_abs_normal_bias: float | None = None,
    min_relative_improvement: float = 0.05,
) -> GateDecision:
    """Evaluate absolute baseline, champion, bias, compatibility, and smoke-test checks."""
    reasons: list[str] = []
    c_mae = challenger_metrics.get("mae", math.inf)
    c_bias = abs(challenger_metrics.get("bias", math.inf))
    p_mae = persistence_metrics.get("mae", math.inf)

    if not all(map(math.isfinite, (c_mae, c_bias, p_mae))):
        reasons.append("Required challenger and persistence metrics must be finite.")
    if c_mae < 0 or p_mae < 0:
        reasons.append("MAE metrics must be non-negative.")
    if c_mae >= p_mae:
        reasons.append(
            f"Condition A failed: challenger MAE ({c_mae:.2f}) >= persistence MAE ({p_mae:.2f})"
        )

    champ_mae = None
    if champion_metrics is not None:
        champ_mae = champion_metrics.get("mae", math.inf)
        if not math.isfinite(champ_mae) or champ_mae < 0:
            reasons.append("Champion MAE is missing or invalid.")
        elif c_mae > (1.0 - min_relative_improvement) * champ_mae:
            target_mae = (1.0 - min_relative_improvement) * champ_mae
            reasons.append(
                f"Condition B failed: challenger MAE ({c_mae:.2f}) > "
                f"{1.0 - min_relative_improvement:.2f} * champion MAE "
                f"({champ_mae:.2f}) = {target_mae:.2f}"
            )

    if c_bias > max_abs_bias:
        reasons.append(f"Condition C failed: |bias| ({c_bias:.2f}) > {max_abs_bias:.2f} pp")
    normal_bias = challenger_metrics.get("normal_bias")
    if normal_bias is not None:
        normal_limit = max_abs_normal_bias if max_abs_normal_bias is not None else max_abs_bias
        if not math.isfinite(normal_bias):
            reasons.append("Normal-regime bias is missing or invalid.")
        elif abs(normal_bias) > normal_limit:
            reasons.append(
                f"Condition C2 failed: |normal-regime bias| ({abs(normal_bias):.2f}) "
                f"> {normal_limit:.2f} pp"
            )
    low_mae = challenger_metrics.get("mae_low")
    persistence_low_mae = persistence_metrics.get("mae_low")
    if low_mae is not None or persistence_low_mae is not None:
        if (
            low_mae is None
            or persistence_low_mae is None
            or not math.isfinite(low_mae)
            or not math.isfinite(persistence_low_mae)
        ):
            reasons.append("Low-level challenger and persistence MAE must both be finite.")
        elif low_mae > persistence_low_mae:
            reasons.append(
                f"Condition C3 failed: low-level MAE ({low_mae:.2f}) "
                f"> persistence low-level MAE ({persistence_low_mae:.2f})"
            )
    if not feature_hash_match:
        reasons.append("Condition D failed: feature schema hash is incompatible.")
    if not smoke_test_passed:
        reasons.append("Condition E failed: bundle load/predict smoke test failed.")

    promoted = not reasons
    if promoted:
        reasons.append("All forecast gate conditions passed.")
    return GateDecision(
        promoted=promoted,
        reasons=reasons,
        metrics_summary={
            "challenger_mae": c_mae,
            "challenger_bias": c_bias,
            "challenger_normal_bias": normal_bias,
            "challenger_low_level_mae": low_mae,
            "persistence_low_level_mae": persistence_low_mae,
            "persistence_mae": p_mae,
            "champion_mae": champ_mae,
            "feature_hash_match": feature_hash_match,
            "smoke_test_passed": smoke_test_passed,
        },
    )


def evaluate_anomaly_gate(
    challenger_metrics: dict[str, float],
    *,
    min_leak_recall: float = 0.90,
    min_sensor_recall: float = 0.95,
    max_false_alarms_per_week: float = 1.0,
    smoke_test_passed: bool = True,
    feature_hash_match: bool = True,
) -> GateDecision:
    """Require recall targets, a bounded false-alarm rate, and a valid bundle."""
    reasons: list[str] = []
    leak_recall = challenger_metrics.get("leak_recall", math.nan)
    sensor_recall = challenger_metrics.get("sensor_recall", math.nan)
    false_alarms = challenger_metrics.get("false_alarms_per_week", math.inf)

    if not all(map(math.isfinite, (leak_recall, sensor_recall, false_alarms))):
        reasons.append("Required anomaly metrics must be finite.")
    if not 0.0 <= leak_recall <= 1.0 or not 0.0 <= sensor_recall <= 1.0 or false_alarms < 0:
        reasons.append("Anomaly recalls must be in [0, 1] and false alarms must be non-negative.")
    if leak_recall < min_leak_recall:
        reasons.append(f"Leak recall ({leak_recall:.2%}) < target ({min_leak_recall:.2%})")
    if sensor_recall < min_sensor_recall:
        reasons.append(f"Sensor recall ({sensor_recall:.2%}) < target ({min_sensor_recall:.2%})")
    if false_alarms > max_false_alarms_per_week:
        reasons.append(
            f"False alarms/wk ({false_alarms:.2f}) > target ({max_false_alarms_per_week:.2f})"
        )
    if not feature_hash_match:
        reasons.append("Anomaly feature schema hash is incompatible.")
    if not smoke_test_passed:
        reasons.append("Anomaly bundle load/score smoke test failed.")

    promoted = not reasons
    if promoted:
        reasons.append("All anomaly gate conditions passed.")
    return GateDecision(
        promoted=promoted,
        reasons=reasons,
        metrics_summary={
            "leak_recall": leak_recall,
            "sensor_recall": sensor_recall,
            "false_alarms_per_week": false_alarms,
            "feature_hash_match": feature_hash_match,
            "smoke_test_passed": smoke_test_passed,
        },
    )


def promote_in_mlflow(
    model_name: str,
    challenger_version: str | int,
    decision: GateDecision,
    *,
    tracking_uri: str | None = None,
) -> bool:
    """Tag a rejection or atomically move champion/previous aliases for a passed version."""
    from mlflow import MlflowClient

    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    client = MlflowClient(tracking_uri=uri)
    version = str(challenger_version)
    if not version.isdigit():
        raise ValueError("Promotion requires an explicit registered model version number.")

    if not decision.promoted:
        client.set_model_version_tag(model_name, version, "validated", "false")
        client.set_model_version_tag(
            model_name, version, "gate_status", f"REJECTED: {'; '.join(decision.reasons)}"
        )
        logger.warning("Rejected %s v%s: %s", model_name, version, decision.reasons)
        return False

    registered_model = client.get_registered_model(model_name)
    current_version = registered_model.aliases.get("champion")
    if current_version is not None and current_version != version:
        client.set_registered_model_alias(model_name, "previous", current_version)

    client.set_registered_model_alias(model_name, "champion", version)
    client.set_model_version_tag(model_name, version, "validated", "true")
    client.set_model_version_tag(model_name, version, "gate_status", "PROMOTED")
    logger.info("Promoted %s v%s to 'champion'", model_name, version)
    return True


def _resolve_version(client: Any, model_name: str, requested: str) -> Any:
    if requested in {"latest", "challenger"}:
        alias = "challenger" if requested == "latest" else requested
        return client.get_model_version_by_alias(model_name, alias)
    if not requested.isdigit():
        raise ValueError("--version must be a version number, 'challenger', or 'latest'.")
    return client.get_model_version(model_name, requested)


def _required_metric(run: Any, key: str) -> float:
    value = run.data.metrics.get(key)
    if value is None or not math.isfinite(value):
        raise ValueError(f"MLflow run {run.info.run_id} is missing finite metric '{key}'.")
    return float(value)


def _forecast_context(data_path: str, params_path: str) -> tuple[Any, list[str]]:
    import pandas as pd

    from wlm.features.forecasting import build_forecasting_features, fit_consumption_profile
    from wlm.features.grid import resample_to_grid
    from wlm.training.sealed import ensure_not_sealed_training_data
    from wlm.training.split import load_split_boundaries
    from wlm.training.train_forecast import NON_FEATURE_COLS

    ensure_not_sealed_training_data(data_path)
    raw = pd.read_parquet(data_path)
    grid = resample_to_grid(raw)
    boundaries = load_split_boundaries(params_path)
    profile = fit_consumption_profile(
        grid,
        train_start=boundaries.train_start,
        train_end=boundaries.val_start - pd.Timedelta(minutes=15),
    )
    features = build_forecasting_features(grid, profile=profile)
    feature_cols = [col for col in features.columns if col not in NON_FEATURE_COLS]
    return features, feature_cols


def _forecast_decision(
    client: Any,
    model_name: str,
    version: Any,
    split: str,
    data_path: str,
    params_path: str,
) -> GateDecision:
    import pandas as pd

    from wlm.models.bundle import ForecastBundle, compute_feature_set_hash

    horizon = model_name.removeprefix("wlm-forecast-")
    run = client.get_run(version.run_id)
    metrics = {
        "mae": _required_metric(run, f"{split}_mae"),
        "bias": _required_metric(run, f"{split}_bias"),
        "normal_bias": _required_metric(run, f"{split}_normal_bias"),
    }
    comparison_path = client.download_artifacts(version.run_id, f"comparison_{horizon}.csv")
    comparison = pd.read_csv(comparison_path, index_col="model")
    if "persistence" not in comparison.index:
        raise ValueError("Candidate comparison artifact has no persistence baseline.")
    persistence_mae = float(comparison.loc["persistence", f"{split}_mae"])
    if not math.isfinite(persistence_mae):
        raise ValueError("Persistence baseline MAE is missing or non-finite.")
    candidate_name = run.data.params.get("best_model", "lgbm_l1")
    blended_name = f"{candidate_name}_blend"
    candidate_row = blended_name if blended_name in comparison.index else candidate_name
    if candidate_row not in comparison.index:
        raise ValueError(f"Candidate comparison artifact is missing model '{candidate_row}'.")
    metrics["mae_low"] = float(comparison.loc[candidate_row, f"{split}_mae_low"])
    persistence_low = float(comparison.loc["persistence", f"{split}_mae_low"])
    if not math.isfinite(metrics["mae_low"]) or not math.isfinite(persistence_low):
        raise ValueError("Low-level candidate and persistence MAE must be finite.")
    persistence_metrics = {"mae": persistence_mae, "mae_low": persistence_low}

    champion_metrics = None
    try:
        champion = client.get_model_version_by_alias(model_name, "champion")
    except Exception:
        champion = None
    if champion is not None and champion.version != version.version:
        champion_run = client.get_run(champion.run_id)
        champion_metrics = {"mae": _required_metric(champion_run, f"{split}_mae")}

    bundle_path = client.download_artifacts(version.run_id, "model_bundle")
    bundle = ForecastBundle.load(bundle_path)
    features, expected_cols = _forecast_context(data_path, params_path)
    expected_hash = compute_feature_set_hash(expected_cols)
    run_hash = run.data.tags.get("feature_set_hash")
    metadata_hash = (bundle.metadata or {}).get("feature_set_hash", bundle.feature_set_hash)
    feature_hash_match = (
        bundle.feature_cols == expected_cols
        and bundle.feature_set_hash == expected_hash
        and run_hash == expected_hash
        and metadata_hash == expected_hash
    )

    smoke_passed = False
    try:
        sample = features.tail(10)
        predictions = bundle.predict(sample)
        smoke_passed = len(predictions) == len(sample) and bool(pd.notna(predictions).all())
    except Exception as exc:
        logger.warning("Forecast bundle smoke test failed: %s", exc)

    return evaluate_forecast_gate(
        metrics,
        persistence_metrics,
        champion_metrics=champion_metrics,
        feature_hash_match=feature_hash_match,
        smoke_test_passed=smoke_passed,
        max_abs_normal_bias={"6h": 2.0, "24h": 3.0}[horizon],
    )


def _anomaly_decision(client: Any, version: Any, split: str, data_path: str) -> GateDecision:
    import pandas as pd

    from wlm.features.anomaly import build_anomaly_features
    from wlm.features.grid import resample_to_grid
    from wlm.models.bundle import AnomalyBundle, compute_feature_set_hash
    from wlm.training.sealed import ensure_not_sealed_training_data

    ensure_not_sealed_training_data(data_path)
    run = client.get_run(version.run_id)
    prefix = f"{split}_"
    metrics = {
        "leak_recall": _required_metric(run, f"{prefix}leak_recall"),
        "sensor_recall": _required_metric(run, f"{prefix}sensor_recall"),
        "false_alarms_per_week": _required_metric(run, f"{prefix}false_alarms_per_week"),
    }
    bundle_path = client.download_artifacts(version.run_id, "model_bundle")
    bundle = AnomalyBundle.load(bundle_path)
    expected_hash = compute_feature_set_hash(list(bundle.detector.feature_cols))
    run_hash = run.data.tags.get("feature_set_hash")
    metadata_hash = (bundle.metadata or {}).get("feature_set_hash")
    feature_hash_match = run_hash == expected_hash and metadata_hash == expected_hash

    smoke_passed = False
    try:
        raw = pd.read_parquet(data_path)
        features = build_anomaly_features(resample_to_grid(raw), raw=raw, profile=bundle.profile)
        sample = features.loc[:, bundle.detector.feature_cols].tail(10)
        scores = bundle.detector.score(sample)
        smoke_passed = len(scores) == len(sample) and bool(pd.notna(scores).all())
    except Exception as exc:
        logger.warning("Anomaly bundle smoke test failed: %s", exc)

    return evaluate_anomaly_gate(
        metrics,
        smoke_test_passed=smoke_passed,
        feature_hash_match=feature_hash_match,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Evaluate and promote an MLflow challenger")
    parser.add_argument(
        "--model",
        required=True,
        choices=["wlm-forecast-6h", "wlm-forecast-24h", "wlm-anomaly-iforest"],
    )
    parser.add_argument("--version", default="challenger")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--mlflow-uri", default=None, help="MLflow tracking URI")
    parser.add_argument("--data", default="data/raw/historical_90d.parquet")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    tracking_uri = args.mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    try:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=tracking_uri)
        version = _resolve_version(client, args.model, args.version)
        if args.model.startswith("wlm-forecast-"):
            decision = _forecast_decision(
                client,
                args.model,
                version,
                args.split,
                args.data,
                args.params,
            )
        else:
            decision = _anomaly_decision(client, version, args.split, args.data)

        print(f"\nPROMOTION GATE: {args.model} v{version.version} ({args.split})")
        print(f"Decision: {'PROMOTED' if decision.promoted else 'REJECTED'}")
        print(f"Metrics: {decision.metrics_summary}")
        for reason in decision.reasons:
            print(f"- {reason}")

        if not promote_in_mlflow(args.model, version.version, decision, tracking_uri=tracking_uri):
            raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as exc:
        logger.error("Promotion gate could not complete: %s", exc)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
