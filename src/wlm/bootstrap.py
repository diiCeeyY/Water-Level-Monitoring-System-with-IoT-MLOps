"""Initialize an empty Compose deployment with telemetry and champion models."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd
import psycopg

from wlm.data.loader import _database_settings

logger = logging.getLogger(__name__)

MODEL_NAMES = {
    "wlm-forecast-6h",
    "wlm-forecast-24h",
    "wlm-anomaly-iforest",
}
MIN_MEASUREMENTS = 50
PARAMS_PATH = Path("/app/params.yaml")
FORECAST_TRIALS = 20


class BootstrapStateError(RuntimeError):
    """Raised when persisted data cannot be safely initialized automatically."""


def choose_action(
    *,
    status: str | None,
    measurement_count: int,
    registered_model_names: set[str],
    champion_model_names: set[str],
) -> Literal["initialize", "skip"]:
    """Choose whether to seed a fresh deployment or preserve an existing one."""
    ready = measurement_count >= MIN_MEASUREMENTS and MODEL_NAMES.issubset(champion_model_names)
    if status == "started":
        return "initialize"
    if status == "complete":
        if ready:
            return "skip"
        raise BootstrapStateError(
            "Bootstrap is marked complete but telemetry or champion models are missing."
        )
    if status is not None:
        raise BootstrapStateError(f"Unknown bootstrap status {status!r}.")
    if ready:
        return "skip"
    if measurement_count == 0 and not registered_model_names:
        return "initialize"
    raise BootstrapStateError(
        "Found a partially populated database or MLflow registry without a bootstrap marker; "
        "refusing to mix seed data or replace models."
    )


def _database_snapshot() -> tuple[str | None, datetime | None, int]:
    with psycopg.connect(**_database_settings()) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS wlm_bootstrap_state (
                    key TEXT PRIMARY KEY CHECK (key = 'initial-stack'),
                    status TEXT NOT NULL CHECK (status IN ('started', 'complete')),
                    seed_end TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            cursor.execute(
                """
                SELECT status, seed_end
                FROM wlm_bootstrap_state
                WHERE key = 'initial-stack'
                """
            )
            row = cursor.fetchone()
            status, seed_end = row if row else (None, None)
            cursor.execute("SELECT COUNT(*) FROM measurements")
            count_row = cursor.fetchone()
            if count_row is None:
                raise RuntimeError("Could not read the measurement row count.")
            measurement_count = int(count_row[0])
    return status, seed_end, measurement_count


def _set_status(status: Literal["started", "complete"], seed_end: datetime) -> None:
    with psycopg.connect(**_database_settings()) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO wlm_bootstrap_state (key, status, seed_end, updated_at)
                VALUES ('initial-stack', %s, %s, now())
                ON CONFLICT (key)
                DO UPDATE SET
                    status = EXCLUDED.status,
                    seed_end = EXCLUDED.seed_end,
                    updated_at = EXCLUDED.updated_at
                """,
                (status, seed_end),
            )


def _registry_snapshot() -> tuple[set[str], set[str]]:
    from mlflow import MlflowClient

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    client = MlflowClient(tracking_uri=tracking_uri)
    models = client.search_registered_models()
    registered_names = {model.name for model in models}
    champion_names = {model.name for model in models if model.aliases.get("champion") is not None}
    return registered_names, champion_names


def _run(command: list[str]) -> None:
    logger.info("Running: %s", " ".join(command))
    subprocess.run(command, check=True)


def shift_seed_timestamps(
    measurements: pd.DataFrame,
    events: pd.DataFrame,
    *,
    now: datetime | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align the generated history's final sample with the current 15-minute grid."""
    end = pd.Timestamp(now or datetime.now(timezone.utc))
    if end.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    target_end = end.floor("15min")

    shifted_measurements = measurements.copy()
    shifted_events = events.copy()
    shifted_measurements["ts"] = pd.to_datetime(shifted_measurements["ts"], utc=True)
    if shifted_measurements.empty or pd.isna(shifted_measurements["ts"].max()):
        raise ValueError("generated seed measurements must contain valid timestamps")
    offset = target_end - shifted_measurements["ts"].max()
    shifted_measurements["ts"] += offset
    shifted_measurements["ts"] = shifted_measurements["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    for column in ("start_time", "end_time"):
        shifted_events[column] = pd.to_datetime(shifted_events[column], utc=True) + offset
    return shifted_measurements, shifted_events


def _initialize(data_dir: Path, seed_end: datetime, champion_names: set[str]) -> None:
    data_path = data_dir / "historical_90d.parquet"
    events_path = data_dir / "events_90d.parquet"
    _run(
        [
            sys.executable,
            "-m",
            "wlm.data.generate",
            "--params",
            str(PARAMS_PATH),
            "--out",
            str(data_dir),
        ]
    )
    measurements = pd.read_parquet(data_path)
    events = pd.read_parquet(events_path)
    seed_measurements, seed_events = shift_seed_timestamps(measurements, events, now=seed_end)
    seed_data_path = data_dir / "bootstrap_measurements.parquet"
    seed_events_path = data_dir / "bootstrap_events.parquet"
    seed_measurements.to_parquet(seed_data_path, index=False)
    seed_events.to_parquet(seed_events_path, index=False)
    _run(
        [
            sys.executable,
            "-m",
            "wlm.data.loader",
            "--data",
            str(seed_data_path),
            "--events",
            str(seed_events_path),
        ]
    )

    for horizon in ("6h", "24h"):
        model_name = f"wlm-forecast-{horizon}"
        if model_name in champion_names:
            continue
        _run(
            [
                sys.executable,
                "-m",
                "wlm.training.train_forecast",
                "--params",
                str(PARAMS_PATH),
                "--data",
                str(data_path),
                "--events",
                str(events_path),
                "--horizon",
                horizon,
                "--trials",
                str(FORECAST_TRIALS),
                "--register",
            ]
        )
        _run(
            [
                sys.executable,
                "-m",
                "wlm.training.gate",
                "--model",
                model_name,
                "--version",
                "challenger",
                "--split",
                "val",
                "--data",
                str(data_path),
                "--params",
                str(PARAMS_PATH),
            ]
        )

    if "wlm-anomaly-iforest" not in champion_names:
        _run(
            [
                sys.executable,
                "-m",
                "wlm.training.train_anomaly",
                "--params",
                str(PARAMS_PATH),
                "--data",
                str(data_path),
                "--events",
                str(events_path),
                "--register",
            ]
        )
        # Anomaly thresholds are calibrated on validation; use its untouched
        # test partition once as the initial release gate.
        _run(
            [
                sys.executable,
                "-m",
                "wlm.training.gate",
                "--model",
                "wlm-anomaly-iforest",
                "--version",
                "challenger",
                "--split",
                "test",
                "--data",
                str(data_path),
                "--params",
                str(PARAMS_PATH),
            ]
        )


def run_bootstrap() -> None:
    status, seed_end, measurement_count = _database_snapshot()
    registered_names, champion_names = _registry_snapshot()
    action = choose_action(
        status=status,
        measurement_count=measurement_count,
        registered_model_names=registered_names,
        champion_model_names=champion_names,
    )
    if action == "skip":
        logger.info("Existing telemetry and champion models are ready; bootstrap is a no-op.")
        return

    if status == "started" and measurement_count >= MIN_MEASUREMENTS:
        if seed_end is None:
            raise BootstrapStateError("Interrupted bootstrap is missing its telemetry time anchor.")
        if MODEL_NAMES.issubset(champion_names):
            _set_status("complete", seed_end)
            logger.info(
                "All bootstrap outputs were already promoted; marked initialization complete."
            )
            return
    if status is None:
        seed_end = pd.Timestamp(datetime.now(timezone.utc)).floor("15min").to_pydatetime()
        _set_status("started", seed_end)
    elif seed_end is None:
        raise BootstrapStateError("Interrupted bootstrap is missing its telemetry time anchor.")

    logger.info("Empty deployment detected; generating seed telemetry and gated champions.")
    with tempfile.TemporaryDirectory(prefix="wlm-bootstrap-") as directory:
        _initialize(Path(directory), seed_end, champion_names)

    _, _, measurement_count = _database_snapshot()
    _, champion_names = _registry_snapshot()
    if not MODEL_NAMES.issubset(champion_names) or measurement_count < MIN_MEASUREMENTS:
        raise BootstrapStateError(
            "Bootstrap commands completed but required telemetry or champion aliases are missing."
        )
    _set_status("complete", seed_end)
    logger.info(
        "Bootstrap complete: %d telemetry rows and champions for %s.",
        measurement_count,
        ", ".join(sorted(MODEL_NAMES)),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_bootstrap()


if __name__ == "__main__":
    main()
