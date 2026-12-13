from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def test_log_to_mlflow_uses_and_cleans_platform_temp_artifacts(monkeypatch, tmp_path):
    pytest.importorskip("sklearn")

    from wlm.training.train_forecast import log_to_mlflow

    artifact_paths: list[Path] = []
    logged_params: dict[str, object] = {}

    class Run:
        info = SimpleNamespace(run_id="test-run")

    class RunContext:
        def __enter__(self):
            return Run()

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    def log_artifact(path):
        artifact_path = Path(path)
        assert artifact_path.is_file()
        artifact_paths.append(artifact_path)

    def log_params(params):
        logged_params.update(params)

    fake_mlflow = SimpleNamespace(
        set_tracking_uri=lambda uri: None,
        set_experiment=lambda name: None,
        active_run=lambda: None,
        start_run=lambda run_name: RunContext(),
        set_tags=lambda tags: None,
        log_params=log_params,
        log_metrics=lambda metrics: None,
        log_artifact=log_artifact,
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

    params_path = tmp_path / "params.yaml"
    params_path.write_text("test: true\n", encoding="utf-8")
    data_path = tmp_path / "data.parquet"
    data_path.write_bytes(b"test data")

    result = {
        "horizon": "6h",
        "feature_cols": ["lag_1"],
        "best_model_name": "ridge",
        "best_naive_name": "persistence",
        "bias_blend_weight": 0.35,
        "normal_bias_labels_available": False,
        "val_metrics": {
            "mae": 1.0,
            "rmse": 1.0,
            "bias": 0.0,
            "skill": 0.1,
            "mae_low": np.nan,
        },
        "test_metrics": {"mae": 1.0, "rmse": 1.0, "bias": 0.0},
        "comparison": pd.DataFrame({"test_mae": [1.0]}),
        "feature_importance": {},
    }

    run_id = log_to_mlflow(result, params_path=params_path, data_path=data_path)

    assert run_id == "test-run"
    assert logged_params["bias_blend_weight"] == 0.35
    temporary_artifacts = [
        path
        for path in artifact_paths
        if path.name.startswith(("comparison_", "feature_list_", "feature_importance_"))
    ]
    assert len(temporary_artifacts) == 2
    assert all(not path.exists() for path in temporary_artifacts)


def test_log_to_mlflow_reuses_training_parent_run(monkeypatch, tmp_path):
    pytest.importorskip("sklearn")

    from wlm.training.train_forecast import log_to_mlflow

    parent_run = SimpleNamespace(info=SimpleNamespace(run_id="parent-run"))
    artifact_paths: list[Path] = []

    def log_artifact(path):
        artifact_paths.append(Path(path))

    fake_mlflow = SimpleNamespace(
        set_tracking_uri=lambda uri: None,
        set_experiment=lambda name: None,
        active_run=lambda: parent_run,
        start_run=lambda **kwargs: pytest.fail("Must not create a second parent run"),
        set_tags=lambda tags: None,
        log_params=lambda params: None,
        log_metrics=lambda metrics: None,
        log_artifact=log_artifact,
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

    params_path = tmp_path / "params.yaml"
    params_path.write_text("test: true\n", encoding="utf-8")
    data_path = tmp_path / "data.parquet"
    data_path.write_bytes(b"test data")
    result = {
        "horizon": "6h",
        "feature_cols": ["lag_1"],
        "best_model_name": "ridge",
        "best_naive_name": "persistence",
        "bias_blend_weight": 0.0,
        "normal_bias_labels_available": False,
        "val_metrics": {
            "mae": 1.0,
            "rmse": 1.0,
            "bias": 0.0,
            "skill": 0.1,
            "mae_low": np.nan,
        },
        "test_metrics": {"mae": 1.0, "rmse": 1.0, "bias": 0.0},
        "comparison": pd.DataFrame({"test_mae": [1.0]}),
        "feature_importance": {},
    }

    assert log_to_mlflow(result, params_path=params_path, data_path=data_path) == "parent-run"
    assert len(artifact_paths) >= 2
