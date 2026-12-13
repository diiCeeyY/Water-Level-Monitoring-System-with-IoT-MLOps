from __future__ import annotations

import hashlib
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from wlm.training import train_forecast
from wlm.training.retrain import (
    _finish_event,
    _json_safe,
    _promote_pair,
    _PromotionRollbackError,
    _restore_aliases,
    build_retraining_boundaries,
    export_snapshot,
    mask_diagnosed_sensor_faults,
    run_retraining,
)
from wlm.training.split import SplitBoundaries, apply_split


def test_retraining_boundaries_reserve_warmup_and_matured_holdout():
    as_of = pd.Timestamp("2026-03-10T12:07:00Z")
    boundaries = build_retraining_boundaries(
        as_of,
        train_window_days=60,
        validation_days=14,
        holdout_days=2,
    )

    assert boundaries.end == pd.Timestamp("2026-03-10T12:15:00Z")
    assert boundaries.end - boundaries.test_start == pd.Timedelta(days=3)
    assert boundaries.val_start - boundaries.train_start == pd.Timedelta(days=46)
    assert boundaries.train_start - boundaries.start == pd.Timedelta(days=7)
    for horizon_steps in (24, 96):
        horizon_boundaries = build_retraining_boundaries(
            as_of,
            train_window_days=60,
            validation_days=14,
            holdout_days=2,
            max_horizon_steps=horizon_steps,
        )
        matured_test_end = horizon_boundaries.end - horizon_steps * pd.Timedelta(minutes=15)
        assert matured_test_end - horizon_boundaries.test_start == pd.Timedelta(days=2)


def test_retraining_boundaries_reject_invalid_windows():
    with pytest.raises(ValueError, match="train_window_days"):
        build_retraining_boundaries(
            "2026-03-10T12:00:00Z",
            train_window_days=14,
            validation_days=14,
            holdout_days=2,
        )


def test_split_can_purge_targets_that_cross_split_boundaries():
    boundaries = SplitBoundaries(
        start=pd.Timestamp("2026-01-01T00:00:00Z"),
        train_start=pd.Timestamp("2026-01-01T00:00:00Z"),
        val_start=pd.Timestamp("2026-01-02T00:00:00Z"),
        test_start=pd.Timestamp("2026-01-03T00:00:00Z"),
        end=pd.Timestamp("2026-01-04T00:00:00Z"),
    )
    features = pd.DataFrame(
        {
            "time": pd.date_range(boundaries.start, boundaries.end, freq="15min"),
            "target": 1.0,
        }
    )

    train, val, test = apply_split(
        features,
        boundaries,
        horizon_col="target",
        horizon_steps=4,
    )

    assert train["time"].max() < boundaries.val_start - pd.Timedelta(hours=1)
    assert val["time"].max() < boundaries.test_start - pd.Timedelta(hours=1)
    assert test["time"].max() < boundaries.end - pd.Timedelta(hours=1)


def test_train_one_horizon_uses_custom_boundaries_and_horizon_purge(monkeypatch):
    expected = SplitBoundaries(
        start=pd.Timestamp("2026-01-01T00:00:00Z"),
        train_start=pd.Timestamp("2026-01-08T00:00:00Z"),
        val_start=pd.Timestamp("2026-02-20T00:00:00Z"),
        test_start=pd.Timestamp("2026-03-06T00:00:00Z"),
        end=pd.Timestamp("2026-03-09T00:15:00Z"),
    )
    observed = {}
    rows = pd.DataFrame(
        {
            "time": pd.date_range("2026-03-01T00:00:00Z", periods=4, freq="15min"),
            "level": [50.0, 51.0, 52.0, 53.0],
            "feature": [0.0, 1.0, 2.0, 3.0],
            "target_level_6h": [51.0, 52.0, 53.0, 54.0],
        }
    )

    def fake_apply_split(_features, boundaries, *, horizon_col, horizon_steps):
        observed.update(
            boundaries=boundaries,
            horizon_col=horizon_col,
            horizon_steps=horizon_steps,
        )
        return rows.copy(), rows.copy(), rows.copy()

    class FakeModel:
        def predict(self, values):
            return np.zeros(len(values))

        @property
        def validation_predictions_(self):
            return np.full(4, 52.0)

    class FakeBaseline:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self, _frame):
            return self

        def predict(self, frame):
            return np.zeros(len(frame))

    monkeypatch.setattr(train_forecast, "apply_split", fake_apply_split)
    monkeypatch.setattr(train_forecast, "_get_feature_columns", lambda _features: ["feature"])
    monkeypatch.setattr(train_forecast, "PersistenceBaseline", FakeBaseline)
    monkeypatch.setattr(train_forecast, "SeasonalNaiveBaseline", FakeBaseline)
    monkeypatch.setattr(train_forecast, "RateExtrapolationBaseline", FakeBaseline)
    monkeypatch.setattr(train_forecast, "train_ridge", lambda *_args, **_kwargs: FakeModel())
    monkeypatch.setattr(train_forecast, "train_lgbm", lambda *_args, **_kwargs: FakeModel())

    result = train_forecast.train_one_horizon(
        rows,
        "6h",
        params={},
        boundaries=expected,
        purge_split_boundaries=True,
    )

    assert observed == {
        "boundaries": expected,
        "horizon_col": "target_level_6h",
        "horizon_steps": 24,
    }
    assert result["bias_blend_weight"] > 0
    assert abs(result["validation_normal_bias"]) <= 2.0
    assert result["test_metrics"]["bias"] > -52.5
    assert result["reference_features"].columns.tolist() == ["level"]


def test_sensor_fault_masking_preserves_rows_and_timestamps():
    measurements = pd.DataFrame(
        {
            "device_id": ["tank-01", "tank-01"],
            "ts": pd.to_datetime(["2026-03-10T12:00:00Z", "2026-03-10T12:01:00Z"]),
            "level_pct": [50.0, 51.0],
            "volume_l": [500.0, 510.0],
            "pump_on": [False, False],
            "sensor_ok": [True, True],
            "diagnosed_sensor_fault": [False, True],
        }
    )

    snapshot, masked_count = mask_diagnosed_sensor_faults(measurements)

    assert len(snapshot) == len(measurements)
    assert snapshot["ts"].equals(measurements["ts"])
    assert masked_count == 1
    assert snapshot.loc[0, "sensor_ok"]
    assert not snapshot.loc[1, "sensor_ok"]
    assert pd.isna(snapshot.loc[1, "level_pct"])
    assert pd.isna(snapshot.loc[1, "volume_l"])


def test_export_snapshot_persists_parquet_and_full_sha256(monkeypatch, tmp_path):
    rows = pd.DataFrame(
        {
            "device_id": ["tank-01", "tank-01"],
            "ts": pd.to_datetime(["2026-03-10T12:00:00Z", "2026-03-10T12:01:00Z"]),
            "level_pct": [50.0, 51.0],
            "volume_l": [500.0, 510.0],
            "pump_on": [False, False],
            "sensor_ok": [True, True],
            "diagnosed_sensor_fault": [False, True],
        }
    )

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    class Engine:
        def connect(self):
            return Connection()

    monkeypatch.setattr("wlm.training.retrain.pd.read_sql", lambda *_args, **_kwargs: rows)
    boundaries = SplitBoundaries(
        start=pd.Timestamp("2026-03-01T00:00:00Z"),
        train_start=pd.Timestamp("2026-03-08T00:00:00Z"),
        val_start=pd.Timestamp("2026-03-09T00:00:00Z"),
        test_start=pd.Timestamp("2026-03-10T00:00:00Z"),
        end=pd.Timestamp("2026-03-11T00:15:00Z"),
    )

    result = export_snapshot(
        Engine(),
        device_id="tank-01",
        boundaries=boundaries,
        as_of="2026-03-10T12:00:00Z",
        output_dir=tmp_path,
    )

    data = result.path.read_bytes()
    saved = pd.read_parquet(result.path)
    assert result.sha256 == hashlib.sha256(data).hexdigest()
    assert result.path.name.endswith(f"{result.sha256[:8]}.parquet")
    assert result.row_count == 2
    assert result.masked_fault_rows == 1
    assert len(saved) == 2
    assert not saved.loc[1, "sensor_ok"]
    assert pd.isna(saved.loc[1, "level_pct"])


def test_json_safe_converts_non_finite_metrics():
    assert _json_safe({"mae": float("inf"), "bias": np.float64("nan")}) == {
        "mae": None,
        "bias": None,
    }


def test_finish_event_persists_champion_version_before_retraining():
    observed = {}

    class Result:
        rowcount = 1

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def execute(self, statement, params):
            observed["statement"] = str(statement)
            observed["params"] = params
            return Result()

    class Engine:
        def begin(self):
            return Connection()

    _finish_event(
        Engine(),
        event_id=3,
        reason={"horizon": "6h"},
        champion_version_before="7",
        challenger_version="8",
        champion_mae=10.0,
        challenger_mae=9.0,
        promoted=False,
        mlflow_run_id="run-id",
    )

    assert "champion_before = :champion_version_before" in observed["statement"]
    assert observed["params"]["champion_version_before"] == "7"


def test_alias_rollback_restores_previous_values_and_removes_new_aliases():
    class RegisteredModel:
        def __init__(self, aliases):
            self.aliases = aliases

    class Client:
        def __init__(self):
            self.aliases = {"champion": "8", "previous": "7", "challenger": "9"}

        def get_registered_model(self, _model_name):
            return RegisteredModel(self.aliases)

        def set_registered_model_alias(self, _model_name, alias, version):
            self.aliases[alias] = str(version)

        def delete_registered_model_alias(self, _model_name, alias):
            del self.aliases[alias]

    client = Client()
    _restore_aliases(client, "wlm-forecast-6h", {"champion": "6"})

    assert client.aliases == {"champion": "6", "challenger": "9"}


@pytest.mark.parametrize(
    ("api_base_url", "api_admin_token", "message"),
    [
        ("not-a-url", "real-token", "API_BASE_URL"),
        ("http://api:8000", "changeme", "API_ADMIN_TOKEN"),
    ],
)
def test_promotion_requires_valid_api_settings_before_side_effects(
    api_base_url,
    api_admin_token,
    message,
):
    with pytest.raises(ValueError, match=message):
        run_retraining(
            Mock(),
            device_id="tank-01",
            as_of="2026-03-10T12:00:00Z",
            api_base_url=api_base_url,
            api_admin_token=api_admin_token,
            apply_promotion=True,
        )


def test_paired_promotion_rolls_back_aliases_when_api_reload_fails(monkeypatch):
    class RegisteredModel:
        def __init__(self, aliases):
            self.aliases = aliases

    class Client:
        def __init__(self):
            self.aliases = {
                "wlm-forecast-6h": {"champion": "3", "previous": "2"},
                "wlm-forecast-24h": {"champion": "5"},
            }
            self.tags = []

        def get_registered_model(self, name):
            return RegisteredModel(self.aliases[name])

        def set_registered_model_alias(self, name, alias, version):
            self.aliases[name][alias] = str(version)

        def delete_registered_model_alias(self, name, alias):
            del self.aliases[name][alias]

        def set_model_version_tag(self, *args):
            self.tags.append(args)

    client = Client()
    before = {name: aliases.copy() for name, aliases in client.aliases.items()}
    reload_calls = []

    def promote(name, version, _decision, *, tracking_uri):
        aliases = client.aliases[name]
        if "champion" in aliases:
            aliases["previous"] = aliases["champion"]
        aliases["champion"] = str(version)
        return True

    def reload(_api_url, _token, *, expected_models):
        reload_calls.append(tuple(expected_models))
        if len(reload_calls) == 1:
            raise RuntimeError("temporary reload failure")

    monkeypatch.setattr("wlm.training.retrain.promote_in_mlflow", promote)
    monkeypatch.setattr("wlm.training.retrain._reload_api", reload)
    pending = [
        {
            "horizon": horizon,
            "model_name": f"wlm-forecast-{horizon}",
            "challenger_version": version,
            "champion_version": champion,
            "aliases_before": before[f"wlm-forecast-{horizon}"],
            "decision": object(),
        }
        for horizon, version, champion in (("6h", "8", "3"), ("24h", "9", "5"))
    ]

    with pytest.raises(RuntimeError, match="aliases were restored"):
        _promote_pair(
            client,
            pending,
            tracking_uri="http://mlflow:5000",
            api_base_url="http://api:8000",
            api_admin_token="test-token",
        )

    assert client.aliases == before
    assert reload_calls == [
        ("wlm-forecast-6h:v8", "wlm-forecast-24h:v9"),
        ("wlm-forecast-6h:v3", "wlm-forecast-24h:v5"),
    ]
    assert len(client.tags) == 2


def test_paired_promotion_reports_uncertain_state_if_rollback_reload_fails(monkeypatch):
    class Client:
        def get_registered_model(self, _name):
            return type("RegisteredModel", (), {"aliases": {"champion": "1"}})()

        def set_registered_model_alias(self, *_args):
            pass

        def delete_registered_model_alias(self, *_args):
            pass

        def set_model_version_tag(self, *_args):
            pass

    monkeypatch.setattr(
        "wlm.training.retrain.promote_in_mlflow",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        "wlm.training.retrain._reload_api",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("reload failure")),
    )
    pending = [
        {
            "horizon": "6h",
            "model_name": "wlm-forecast-6h",
            "challenger_version": "2",
            "champion_version": "1",
            "aliases_before": {"champion": "1"},
            "decision": object(),
        }
    ]

    with pytest.raises(_PromotionRollbackError, match="rollback could not be confirmed"):
        _promote_pair(
            Client(),
            pending,
            tracking_uri="http://mlflow:5000",
            api_base_url="http://api:8000",
            api_admin_token="test-token",
        )
