from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from wlm.data import generate as generate_cli
from wlm.training import train_anomaly, train_forecast
from wlm.training.sealed import ensure_not_sealed_training_data, evaluate_sealed_once


class _FakeMlflowClient:
    def __init__(self) -> None:
        self.tags: dict[str, dict[str, str]] = {}

    def get_run(self, run_id: str) -> SimpleNamespace:
        return SimpleNamespace(data=SimpleNamespace(tags=self.tags.setdefault(run_id, {})))

    def set_tag(self, run_id: str, key: str, value: str) -> None:
        self.tags.setdefault(run_id, {})[key] = value


def test_training_path_guard_allows_raw_but_rejects_sealed(tmp_path: Path) -> None:
    ensure_not_sealed_training_data("data/raw/historical.parquet", project_root=tmp_path)

    with pytest.raises(ValueError, match="sealed holdout"):
        ensure_not_sealed_training_data("data/sealed/measurements.parquet", project_root=tmp_path)


def test_forecast_training_rejects_sealed_path_before_read(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_forecast",
            "--data",
            "data/sealed/measurements.parquet",
            "--no-mlflow",
        ],
    )
    monkeypatch.setattr(
        train_forecast.pd,
        "read_parquet",
        lambda *_args, **_kwargs: pytest.fail("sealed data was read"),
    )

    with pytest.raises(ValueError, match="sealed holdout"):
        train_forecast.main()


def test_anomaly_training_rejects_sealed_path_before_read(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        train_anomaly.pd,
        "read_parquet",
        lambda *_args, **_kwargs: pytest.fail("sealed data was read"),
    )

    with pytest.raises(ValueError, match="sealed holdout"):
        train_anomaly.train_and_evaluate_anomaly(
            "data/sealed/measurements.parquet",
            "data/raw/events_90d.parquet",
            no_mlflow=True,
        )


def test_anomaly_training_rejects_sealed_events_before_read(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        train_anomaly.pd,
        "read_parquet",
        lambda *_args, **_kwargs: pytest.fail("sealed data was read"),
    )

    with pytest.raises(ValueError, match="sealed holdout"):
        train_anomaly._train_anomaly(
            "data/raw/historical_90d.parquet",
            "data/sealed/events_90d.parquet",
        )


def test_generator_cli_can_override_seed(tmp_path, monkeypatch) -> None:
    captured: dict = {}

    def fake_generate_dataset(params, _tank):
        captured.update(params)
        import pandas as pd

        return pd.DataFrame({"value": [1]}), pd.DataFrame({"value": [2]})

    monkeypatch.setattr(generate_cli, "generate_dataset", fake_generate_dataset)
    monkeypatch.setattr(generate_cli, "load_tank_config", lambda: object())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate",
            "--params",
            str(Path(__file__).resolve().parents[2] / "params.yaml"),
            "--seed",
            "20261",
            "--split-days",
            "63",
            "12",
            "15",
            "--out",
            str(tmp_path),
        ],
    )

    generate_cli.main()

    assert captured["seed"] == 20261
    assert captured["split"]["days"] == [63, 12, 15]
    assert (tmp_path / "historical_90d.parquet").exists()
    assert (tmp_path / "events_90d.parquet").exists()


def test_sealed_evaluation_claims_all_runs_and_cannot_be_repeated() -> None:
    client = _FakeMlflowClient()
    calls = 0

    def score():
        nonlocal calls
        calls += 1
        return {"mae_24h": 1.0}

    result = evaluate_sealed_once(["run-6h", "run-24h"], score, client=client)

    assert result == {"mae_24h": 1.0}
    assert calls == 1
    assert all(client.tags[run_id]["sealed_eval_done"] == "true" for run_id in client.tags)
    with pytest.raises(RuntimeError, match="already claimed"):
        evaluate_sealed_once(["run-6h", "run-24h"], score, client=client)
    assert calls == 1


def test_sealed_evaluation_does_not_retry_after_scoring_failure() -> None:
    client = _FakeMlflowClient()

    def fail():
        raise RuntimeError("evaluation failed")

    with pytest.raises(RuntimeError, match="evaluation failed"):
        evaluate_sealed_once(["run"], fail, client=client)

    assert client.tags["run"]["sealed_eval_started"] == "true"
    assert client.tags["run"]["sealed_eval_status"] == "failed"
    assert "sealed_eval_done" not in client.tags["run"]
    with pytest.raises(RuntimeError, match="already claimed"):
        evaluate_sealed_once(["run"], lambda: pytest.fail("must not retry"), client=client)
