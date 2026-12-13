"""Verify paired MLflow promotion and in-place FastAPI champion reload."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.dummy import DummyRegressor
from worker_retraining_fixture import _connect_fixture_db, _copy_measurements, _sha256

from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
from wlm.models.bundle import AnomalyBundle, ForecastBundle
from wlm.training.gate import evaluate_forecast_gate
from wlm.training.retrain import _promote_pair

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("api_promotion_fixture")

HORIZONS = {"6h": 6, "24h": 24}
DEVICE_ID = "tank-01"
AS_OF = "2026-09-28T23:59:00Z"
SOURCE_CACHE = Path("/fixture/serving_cache")
STATE_PATH = Path("/data/snapshots/api_promotion_fixture_state.json")
REPORT_PATH = Path("/results/30_successful_promotion_api_reload_20261211.json")


def _read_json(method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if path == "/admin/reload":
        headers["X-Admin-Token"] = os.environ["API_ADMIN_TOKEN"]
    request = Request(
        f"{os.environ['API_BASE_URL'].rstrip('/')}{path}",
        data=data,
        headers=headers,
        method=method,
    )
    with urlopen(request, timeout=30) as response:
        payload = json.loads(response.read())
    if not isinstance(payload, dict):
        raise ValueError(f"API {path} returned a non-object response.")
    return payload


def _wait_for_api() -> dict[str, Any]:
    deadline = time.monotonic() + 120
    last_error: str | None = None
    while time.monotonic() < deadline:
        try:
            ready = _read_json("GET", "/ready")
            if ready.get("status") == "ready" and ready.get("models_loaded") is True:
                return ready
            last_error = f"API readiness response was {ready!r}."
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            last_error = str(exc)
        time.sleep(2)
    raise TimeoutError(f"FastAPI did not become ready: {last_error}")


def _mlflow_client() -> MlflowClient:
    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(tracking_uri)
    return MlflowClient(tracking_uri=tracking_uri)


def _wait_version(client: MlflowClient, name: str, version: str) -> Any:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        item = client.get_model_version(name, version)
        if item.status == "READY":
            return item
        time.sleep(1)
    raise TimeoutError(f"MLflow version {name} v{version} did not become READY.")


def _register_bundle(
    client: MlflowClient,
    *,
    name: str,
    local_path: Path,
    run_name: str,
    params: dict[str, str],
    metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "fixture_type": "promotion_api_integration",
                "candidate_quality": "not_evaluated",
            }
        )
        mlflow.log_params(params)
        if metrics:
            mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(local_path), artifact_path="model_bundle")
        run_id = run.info.run_id
    version = client.create_model_version(
        name=name,
        source=f"runs:/{run_id}/model_bundle",
        run_id=run_id,
        tags={"fixture_type": "promotion_api_integration"},
    )
    version = _wait_version(client, name, str(version.version))
    return {
        "version": str(version.version),
        "run_id": run_id,
        "source": version.source,
        "artifact_sha256": _sha256(local_path),
    }


def _save_state(state: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _load_state() -> dict[str, Any]:
    if not STATE_PATH.is_file():
        raise FileNotFoundError(f"Fixture state is missing: {STATE_PATH}")
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def prepare() -> dict[str, Any]:
    client = _mlflow_client()
    expected_names = {
        "wlm-forecast-6h",
        "wlm-forecast-24h",
        "wlm-anomaly-iforest",
    }
    existing = {model.name for model in client.search_registered_models()}
    if expected_names.intersection(existing):
        raise RuntimeError("The disposable MLflow registry is not empty.")
    mlflow.set_experiment("wlm-forecast-promotion-api-fixture")

    starts: dict[str, dict[str, Any]] = {}
    for horizon in HORIZONS:
        name = f"wlm-forecast-{horizon}"
        bundle_path = SOURCE_CACHE / name
        bundle = ForecastBundle.load(bundle_path)
        if bundle.model_name != name or bundle.horizon != horizon:
            raise ValueError(f"Source bundle identity mismatch for {name}.")
        val_mae = float(bundle.metadata["val_mae"])
        client.create_registered_model(name)
        registered = _register_bundle(
            client,
            name=name,
            local_path=bundle_path,
            run_name=f"fixture-incumbent-{horizon}",
            params={
                "source": "repository_serving_cache",
                "horizon": horizon,
            },
            metrics={"val_mae": val_mae},
        )
        client.set_registered_model_alias(name, "champion", registered["version"])
        starts[horizon] = {
            "model_name": name,
            "version": registered["version"],
            "run_id": registered["run_id"],
            "bundle_sha256": registered["artifact_sha256"],
            "model_sha256": _sha256(bundle_path / "model.joblib"),
            "feature_set_hash": bundle.feature_set_hash,
            "validation_mae_pp": val_mae,
        }

    anomaly_path = SOURCE_CACHE / "wlm-anomaly-iforest"
    anomaly = AnomalyBundle.load(anomaly_path)
    client.create_registered_model(anomaly.model_name)
    registered_anomaly = _register_bundle(
        client,
        name=anomaly.model_name,
        local_path=anomaly_path,
        run_name="fixture-incumbent-anomaly",
        params={"source": "repository_serving_cache", "model": "anomaly"},
        metrics={
            "test_leak_recall": float(anomaly.metadata["test_leak_recall"]),
            "test_sensor_recall": float(anomaly.metadata["test_sensor_recall"]),
        },
    )
    client.set_registered_model_alias(anomaly.model_name, "champion", registered_anomaly["version"])

    baseline = pd.read_parquet("/fixture/historical_90d.parquet")
    baseline["ts"] = pd.to_datetime(baseline["ts"], utc=True, errors="raise")
    with _connect_fixture_db() as connection:
        existing_rows = connection.execute("SELECT count(*) FROM measurements").fetchone()[0]
        if existing_rows:
            raise RuntimeError("The disposable database already contains measurements.")
        with connection.transaction():
            inserted = _copy_measurements(connection, baseline)

    state = {
        "experiment": "paired_promotion_and_fastapi_reload_integration",
        "fixture_type": "prepared integration pair; no retrained-model quality claim",
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "device_id": DEVICE_ID,
        "fixed_request": {"device_id": DEVICE_ID, "as_of": AS_OF},
        "measurement_rows_inserted": inserted,
        "starting_champions": starts,
        "starting_anomaly": {
            "model_name": anomaly.model_name,
            "version": registered_anomaly["version"],
            "run_id": registered_anomaly["run_id"],
            "bundle_sha256": registered_anomaly["artifact_sha256"],
        },
        "promotion": {},
    }
    _save_state(state)
    return state


def _models_by_name(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    models = payload.get("models")
    if not isinstance(models, list):
        raise ValueError("FastAPI /v1/models response has no models list.")
    return {
        str(item["model"]): item for item in models if isinstance(item, dict) and "model" in item
    }


def _forecast_items(payload: dict[str, Any]) -> dict[int, dict[str, Any]]:
    forecasts = payload.get("forecasts")
    if not isinstance(forecasts, list):
        raise ValueError("FastAPI forecast response has no forecasts list.")
    items = {
        int(item["horizon_h"]): item
        for item in forecasts
        if isinstance(item, dict) and "horizon_h" in item
    }
    if set(items) != {6, 24}:
        raise ValueError("FastAPI forecast response must contain the 6h and 24h horizons.")
    return items


def _load_fixed_telemetry() -> pd.DataFrame:
    as_of = pd.Timestamp(AS_OF)
    with _connect_fixture_db() as connection:
        rows = connection.execute(
            """
            SELECT time AS ts, device_id, distance_cm, level_pct, volume_l,
                   pump_on, sensor_ok, rssi
            FROM measurements
            WHERE device_id = %s
              AND time >= %s
              AND time <= %s
            ORDER BY time ASC
            """,
            (DEVICE_ID, as_of - pd.Timedelta(days=8), as_of),
        ).fetchall()
    columns = [
        "ts",
        "device_id",
        "distance_cm",
        "level_pct",
        "volume_l",
        "pump_on",
        "sensor_ok",
        "rssi",
    ]
    raw = pd.DataFrame.from_records(rows, columns=columns)
    raw["ts"] = pd.to_datetime(raw["ts"], utc=True, errors="raise")
    return raw


def _direct_predictions(versions: dict[str, str]) -> dict[str, dict[str, Any]]:
    raw = _load_fixed_telemetry()
    if raw.empty:
        raise ValueError("Fixed inference request has no telemetry in the disposable database.")
    grid = resample_to_grid(raw)
    predictions: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="api-promotion-direct-") as directory:
        feature_bundle_path = Path(
            mlflow.artifacts.download_artifacts(
                artifact_uri=f"models:/wlm-forecast-6h/{versions['6h']}",
                dst_path=directory,
            )
        )
        feature_bundle = ForecastBundle.load(feature_bundle_path)
        features = build_forecasting_features(grid, profile=feature_bundle.profile)
        latest = features.iloc[[-1]]
        for horizon, version in versions.items():
            path = Path(
                mlflow.artifacts.download_artifacts(
                    artifact_uri=f"models:/wlm-forecast-{horizon}/{version}",
                    dst_path=directory,
                )
            )
            bundle = ForecastBundle.load(path)
            direct = float(bundle.predict(latest)[0])
            predictions[horizon] = {
                "version": version,
                "direct_prediction_pct": direct,
                "api_expected_rounded_pct": round(direct, 1),
            }
    return predictions


def capture_baseline() -> dict[str, Any]:
    state = _load_state()
    client = _mlflow_client()
    ready = _wait_for_api()
    aliases: dict[str, dict[str, str]] = {}
    for horizon in HORIZONS:
        name = f"wlm-forecast-{horizon}"
        champion = client.get_model_version_by_alias(name, "champion")
        aliases[horizon] = {
            "model_name": name,
            "version": str(champion.version),
            "run_id": champion.run_id,
        }
        if aliases[horizon]["version"] != state["starting_champions"][horizon]["version"]:
            raise ValueError(f"Unexpected starting champion for {name}.")

    loaded = _models_by_name(_read_json("GET", "/v1/models"))
    for horizon in HORIZONS:
        name = f"wlm-forecast-{horizon}"
        if loaded.get(name, {}).get("version") != aliases[horizon]["version"]:
            raise ValueError(f"FastAPI did not load the starting champion for {name}.")

    request_body = state["fixed_request"]
    response = _read_json("POST", "/v1/forecast", request_body)
    forecasts = _forecast_items(response)
    direct = _direct_predictions({h: aliases[h]["version"] for h in HORIZONS})
    for horizon, horizon_hours in HORIZONS.items():
        item = forecasts[horizon_hours]
        expected = direct[horizon]["api_expected_rounded_pct"]
        if (
            item["version"] != aliases[horizon]["version"]
            or abs(float(item["pred_level_pct"]) - expected) > 0.051
        ):
            raise ValueError(f"Starting FastAPI inference did not match {horizon} artifact.")

    state["baseline"] = {
        "ready": ready,
        "registry_champions": aliases,
        "fastapi_loaded_models": loaded,
        "fixed_request": request_body,
        "api_response": response,
        "direct_artifact_comparison": direct,
        "api_container_id": os.environ["API_CONTAINER_ID"],
        "api_started_at": os.environ["API_STARTED_AT"],
    }
    _save_state(state)
    return state["baseline"]


def promote_pair() -> dict[str, Any]:
    state = _load_state()
    client = _mlflow_client()
    baseline_versions = {
        horizon: state["starting_champions"][horizon]["version"] for horizon in HORIZONS
    }
    direct_before = _direct_predictions(baseline_versions)
    raw = _load_fixed_telemetry()
    grid = resample_to_grid(raw)
    source_6h = ForecastBundle.load(SOURCE_CACHE / "wlm-forecast-6h")
    features = build_forecasting_features(grid, profile=source_6h.profile)
    latest = features.iloc[[-1]]

    pending: list[dict[str, Any]] = []
    candidate_versions: dict[str, str] = {}
    gate_results: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="api-promotion-candidate-") as directory:
        for horizon, hours in HORIZONS.items():
            name = f"wlm-forecast-{horizon}"
            champion_version = baseline_versions[horizon]
            champion_mae = float(state["starting_champions"][horizon]["validation_mae_pp"])
            candidate_mae = champion_mae * 0.01
            persistence_mae = max(champion_mae * 2.0, candidate_mae + 1.0)
            bundle = ForecastBundle.load(SOURCE_CACHE / name)
            constant = 58.2 if hours == 6 else 42.6
            dummy = DummyRegressor(strategy="constant", constant=constant)
            dummy.fit(np.zeros((1, len(bundle.feature_cols))), np.array([constant]))
            bundle.model = dummy
            bundle.version = "2"
            bundle.metadata = {"fixture_only": True, "candidate_quality": "not_evaluated"}
            smoke_predictions = bundle.predict(latest)
            smoke_passed = len(smoke_predictions) == 1 and bool(
                np.isfinite(smoke_predictions).all()
            )
            candidate_path = Path(directory) / name
            bundle.save(candidate_path)
            decision = evaluate_forecast_gate(
                {"mae": candidate_mae, "bias": 0.0},
                {"mae": persistence_mae},
                champion_metrics={"mae": champion_mae},
                feature_hash_match=bundle.feature_set_hash
                == state["starting_champions"][horizon]["feature_set_hash"],
                smoke_test_passed=smoke_passed,
            )
            if not decision.promoted:
                raise ValueError(f"Prepared {horizon} candidate did not pass the gate.")

            registered = _register_bundle(
                client,
                name=name,
                local_path=candidate_path,
                run_name=f"fixture-passing-candidate-{horizon}",
                params={
                    "fixture_only": "true",
                    "candidate_quality": "not_evaluated",
                    "horizon": horizon,
                },
                metrics={
                    "fixture_gate_mae": candidate_mae,
                    "fixture_gate_bias": 0.0,
                    "fixture_persistence_mae": persistence_mae,
                    "fixture_champion_mae": champion_mae,
                },
            )
            candidate_version = registered["version"]
            candidate_versions[horizon] = candidate_version
            client.set_registered_model_alias(name, "challenger", candidate_version)
            gate_results[horizon] = {
                "decision": "PASS",
                "reasons": decision.reasons,
                "metrics_summary": decision.metrics_summary,
                "inputs_are_synthetic_gate_fixture": True,
                "model_sha256": _sha256(candidate_path / "model.joblib"),
                "bundle_sha256": registered["artifact_sha256"],
                "smoke_prediction_pct": float(smoke_predictions[0]),
            }
            model = client.get_registered_model(name)
            pending.append(
                {
                    "horizon": horizon,
                    "model_name": name,
                    "challenger_version": candidate_version,
                    "champion_version": champion_version,
                    "aliases_before": {
                        alias: str(version)
                        for alias, version in model.aliases.items()
                        if alias in {"champion", "previous"}
                    },
                    "decision": decision,
                }
            )

    _promote_pair(
        client,
        pending,
        tracking_uri=os.environ["MLFLOW_TRACKING_URI"],
        api_base_url=os.environ["API_BASE_URL"],
        api_admin_token=os.environ["API_ADMIN_TOKEN"],
    )
    aliases_after: dict[str, dict[str, str]] = {}
    for horizon in HORIZONS:
        name = f"wlm-forecast-{horizon}"
        champion = client.get_model_version_by_alias(name, "champion")
        if str(champion.version) != candidate_versions[horizon]:
            raise ValueError(f"Registry champion alias did not move for {name}.")
        aliases_after[horizon] = {
            "model_name": name,
            "version": str(champion.version),
            "run_id": champion.run_id,
        }
    promotion = {
        "fixture_pair": True,
        "candidate_quality_assessed": False,
        "gate_policy": {
            "minimum_relative_improvement": 0.05,
            "maximum_absolute_bias_pp": 2.0,
        },
        "gate_results": gate_results,
        "starting_artifact_direct_predictions": direct_before,
        "candidate_versions": candidate_versions,
        "registry_champions_after": aliases_after,
        "reload_response": {
            "route": "POST /admin/reload",
            "executed_by": "_promote_pair",
            "http_status": 200,
            "expected_forecast_versions": [
                f"wlm-forecast-{horizon}:v{candidate_versions[horizon]}" for horizon in HORIZONS
            ],
        },
    }
    state["promotion"] = promotion
    _save_state(state)
    return promotion


def verify() -> dict[str, Any]:
    state = _load_state()
    if not state.get("baseline") or not state.get("promotion"):
        raise ValueError("Baseline capture and pair promotion must complete before verification.")
    client = _mlflow_client()
    after_loaded = _models_by_name(_read_json("GET", "/v1/models"))
    request_body = state["fixed_request"]
    after_response = _read_json("POST", "/v1/forecast", request_body)
    after_forecasts = _forecast_items(after_response)
    aliases_after: dict[str, dict[str, str]] = {}
    expected_versions: dict[str, str] = {}
    for horizon in HORIZONS:
        name = f"wlm-forecast-{horizon}"
        champion = client.get_model_version_by_alias(name, "champion")
        version = str(champion.version)
        expected_versions[horizon] = version
        aliases_after[horizon] = {
            "model_name": name,
            "version": version,
            "run_id": champion.run_id,
        }
        if (
            version != state["promotion"]["candidate_versions"][horizon]
            or after_loaded.get(name, {}).get("version") != version
            or after_forecasts[HORIZONS[horizon]].get("version") != version
        ):
            raise ValueError(f"Post-promotion registry/API version mismatch for {name}.")

    direct = _direct_predictions(expected_versions)
    inference_comparisons: dict[str, dict[str, Any]] = {}
    for horizon, hours in HORIZONS.items():
        api_value = float(after_forecasts[hours]["pred_level_pct"])
        direct_value = direct[horizon]["direct_prediction_pct"]
        expected_rounded = direct[horizon]["api_expected_rounded_pct"]
        delta = abs(api_value - expected_rounded)
        if delta > 0.051:
            raise ValueError(f"Post-promotion {horizon} API inference differs from artifact.")
        inference_comparisons[horizon] = {
            "api_model_version": after_forecasts[hours]["version"],
            "api_prediction_pct": api_value,
            "direct_artifact_prediction_pct": direct_value,
            "api_rounded_direct_prediction_pct": expected_rounded,
            "absolute_delta_pp": delta,
            "within_rounding_tolerance": True,
        }

    container_id_after = os.environ["API_CONTAINER_ID"]
    started_at_after = os.environ["API_STARTED_AT"]
    container_id_unchanged = container_id_after == state["baseline"]["api_container_id"]
    started_at_unchanged = started_at_after == state["baseline"]["api_started_at"]
    baseline_loaded_at = {
        name: item["loaded_at"] for name, item in state["baseline"]["fastapi_loaded_models"].items()
    }
    reloaded_at = {name: item["loaded_at"] for name, item in after_loaded.items()}
    if not container_id_unchanged or not started_at_unchanged:
        raise ValueError("FastAPI container restarted during the reload test.")
    if all(reloaded_at.get(name) == baseline_loaded_at.get(name) for name in reloaded_at):
        raise ValueError("FastAPI loaded_at timestamps did not change after /admin/reload.")

    report = {
        **state,
        "phase": "verified",
        "api_after_promotion": {
            "fastapi_loaded_models": after_loaded,
            "registry_champions": aliases_after,
            "fixed_request": request_body,
            "fixed_requests_by_horizon": {horizon: request_body for horizon in HORIZONS},
            "api_response": after_response,
            "direct_artifact_comparison": direct,
            "inference_comparisons": inference_comparisons,
            "container_id": container_id_after,
            "started_at": started_at_after,
            "image_id": os.environ["API_IMAGE_ID"],
            "container_id_unchanged": container_id_unchanged,
            "started_at_unchanged": started_at_unchanged,
            "reloaded_without_restart": True,
        },
        "result": {
            "paired_promotion_passed": True,
            "registry_and_api_versions_match": True,
            "fixed_inference_matches_expected_artifacts": True,
            "service_restart_required": False,
            "integration_test_only": True,
            "retrained_model_quality_evidence": False,
        },
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "baseline", "promote", "verify"))
    phase = parser.parse_args().phase
    result = {
        "prepare": prepare,
        "baseline": capture_baseline,
        "promote": promote_pair,
        "verify": verify,
    }[phase]()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
