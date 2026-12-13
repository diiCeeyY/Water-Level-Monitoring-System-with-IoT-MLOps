from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wlm.models.bundle import ForecastBundle
from wlm.validation.sealed_eval import (
    FROZEN_RUNS,
    SEED,
    _attach_grid_volume,
    _validate_evaluation_run,
    replay_production_alerts,
    summarize_horizon,
)


class _ConstantModel:
    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.full(len(features), 50.0)


class _EvaluationRunClient:
    def __init__(
        self, tags: dict[str, str], duplicate: bool = False, expected_seed: int = SEED
    ) -> None:
        self.run = type(
            "Run",
            (),
            {
                "info": type("Info", (), {"run_id": "evaluation-run", "experiment_id": "1"})(),
                "data": type("Data", (), {"tags": tags})(),
            },
        )()
        self.duplicate = duplicate
        self.expected_seed = expected_seed

    def get_run(self, _run_id: str):
        return self.run

    def get_experiment(self, _experiment_id: str):
        return type("Experiment", (), {"name": "wlm-sealed-evaluation"})()

    def search_runs(self, _experiment_ids, filter_string: str, max_results: int):
        assert filter_string == f"tags.evaluation_seed = '{self.expected_seed}'"
        assert max_results == 1000
        return [self.run, self.run] if self.duplicate else [self.run]


def test_attach_grid_volume_adds_serving_volume_by_timestamp() -> None:
    times = pd.date_range("2026-09-14T12:00:00Z", periods=2, freq="15min")
    features = pd.DataFrame({"time": times, "level": [50.0, 49.0]})
    grid = pd.DataFrame({"time": times, "volume_l": [589.0, 577.22]})

    enriched = _attach_grid_volume(features, grid)

    assert enriched["volume_l"].tolist() == [589.0, 577.22]
    assert "volume_l" not in features


def test_replacement_evaluation_run_must_be_unique_for_frozen_seed() -> None:
    tags = {
        "evaluation_type": "sealed_holdout_replacement",
        "evaluation_seed": str(SEED),
        "candidate_6h_run_id": FROZEN_RUNS["6h"][2],
        "candidate_24h_run_id": FROZEN_RUNS["24h"][2],
        "candidate_anomaly_run_id": FROZEN_RUNS["anomaly"][2],
        "evaluation_policy": "docs/SEALED_EVALUATION_REPLACEMENT.md",
    }

    _validate_evaluation_run(_EvaluationRunClient(tags), "evaluation-run")

    with pytest.raises(RuntimeError, match="different MLflow run already exists"):
        _validate_evaluation_run(_EvaluationRunClient(tags, duplicate=True), "evaluation-run")


def test_independent_evaluation_run_validates_its_own_seed_and_policy() -> None:
    seed = 20261211
    policy_path = "docs/SEALED_EVALUATION_INDEPENDENT_20261211.md"
    tags = {
        "evaluation_type": "sealed_holdout_independent",
        "evaluation_seed": str(seed),
        "candidate_6h_run_id": FROZEN_RUNS["6h"][2],
        "candidate_24h_run_id": FROZEN_RUNS["24h"][2],
        "candidate_anomaly_run_id": FROZEN_RUNS["anomaly"][2],
        "evaluation_policy": policy_path,
    }

    client = _EvaluationRunClient(tags, expected_seed=seed)
    _validate_evaluation_run(
        client,
        "evaluation-run",
        seed=seed,
        evaluation_type="sealed_holdout_independent",
        evaluation_policy=policy_path,
    )

    with pytest.raises(RuntimeError, match=f"evaluation seed {seed}"):
        _validate_evaluation_run(
            _EvaluationRunClient(tags, duplicate=True, expected_seed=seed),
            "evaluation-run",
            seed=seed,
            evaluation_type="sealed_holdout_independent",
            evaluation_policy=policy_path,
        )


def test_summarize_horizon_applies_naive_low_level_and_regime_gates() -> None:
    target_times = pd.date_range("2026-09-14T12:00:00Z", periods=4, freq="h")
    predictions = pd.DataFrame(
        {
            "target_time": target_times,
            "level_now": [50.0, 35.0, 30.0, 20.0],
            "y_true": [60.0, 45.0, 20.0, 10.0],
            "y_pred": [59.0, 43.0, 23.0, 11.0],
            "y_persist": [58.0, 42.0, 18.0, 14.0],
            "y_seasonal": [61.0, 47.0, 19.0, 15.0],
        }
    )
    events = pd.DataFrame(
        {
            "event_type": ["supply_outage"],
            "start_time": [target_times[-1]],
            "end_time": [target_times[-1] + pd.Timedelta(minutes=15)],
        }
    )

    report = summarize_horizon(predictions, events, "6h")

    assert report["best_baseline"] == "seasonal_naive"
    assert report["mae_beats_best_naive"] is True
    assert report["low_level_mae_not_worse_than_best_naive"] is True
    assert report["normal_bias_pp"] == 0.0
    assert report["normal_bias_passed"] is True
    assert report["outage_rows"] == 1
    assert report["outage_bias_pp"] == 1.0
    assert report["pooled_bias_within_old_2pp_gate"] is True


def test_production_alert_replay_runs_without_a_critical_crossing() -> None:
    times = pd.date_range("2026-09-14T00:00:00Z", periods=96, freq="15min")
    level = np.full(len(times), 50.0)
    raw = pd.DataFrame(
        {
            "device_id": "tank-1",
            "ts": times,
            "level_pct": level,
            "volume_l": level * 11.78,
            "pump_on": False,
            "sensor_ok": True,
        }
    )
    forecast_features = pd.DataFrame(
        {
            "device_id": "tank-1",
            "time": times,
            "level": level,
            "volume_l": level * 11.78,
            "outflow_lph_1h": 18.0,
            "valid_frac": 1.0,
        }
    )
    anomaly_features = pd.DataFrame({"time": times, "level": level})
    profile = pd.DataFrame(
        [
            {"local_hour": hour, "is_weekend": weekend, "expected_outflow_lph": 18.0}
            for hour in range(24)
            for weekend in (False, True)
        ]
    )
    forecast_6h = ForecastBundle(_ConstantModel(), "6h", [], profile, "wlm-forecast-6h")
    forecast_24h = ForecastBundle(_ConstantModel(), "24h", [], profile, "wlm-forecast-24h")

    report = replay_production_alerts(
        raw,
        forecast_features,
        anomaly_features,
        forecast_6h,
        forecast_24h,
        test_start=times[0],
        test_end=times[-1] + pd.Timedelta(minutes=15),
    )

    assert report["status"] == "NOT VERIFIED"
    assert report["critical_crossings"] == []
    assert report["false_alarms_per_week"] == 0.0
