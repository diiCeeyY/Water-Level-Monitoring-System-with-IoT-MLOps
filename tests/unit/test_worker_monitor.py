from __future__ import annotations

import json
import subprocess
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from wlm.models.bundle import ForecastBundle
from wlm.monitoring.drift import DRIFT_FEATURES, DriftResult, FeatureDriftResult
from wlm.worker import monitor, scheduler


def test_retraining_subprocess_has_hard_timeout_and_does_not_promote(monkeypatch):
    observed = {}

    def run(command, *, timeout, check):
        observed.update(command=command, timeout=timeout, check=check)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(monitor.subprocess, "run", run)
    monitor._run_retraining(
        object(),
        as_of=datetime(2026, 12, 8, tzinfo=timezone.utc),
        device_id="tank-01",
        params_path="/app/params.yaml",
        reason={"rolling_mae_6h": 3.2},
        timeout_seconds=1800,
    )

    assert observed["timeout"] == 1800
    assert observed["check"] is False
    assert observed["command"][0:3] == [
        monitor.sys.executable,
        "-m",
        "wlm.training.retrain",
    ]
    assert "--apply-promotion" not in observed["command"]


def test_retraining_timeout_finalizes_events_and_dispatches_alerts(monkeypatch):
    finalized = []
    dispatched = []

    def run(*_args, **_kwargs):
        raise subprocess.TimeoutExpired("retrain", 30)

    monkeypatch.setattr(monitor.subprocess, "run", run)
    monkeypatch.setattr(
        monitor,
        "_finalize_interrupted_events",
        lambda _engine, **kwargs: finalized.append(kwargs) or 2,
    )
    monkeypatch.setattr(
        monitor, "dispatch_pending_alerts", lambda engine: dispatched.append(engine)
    )
    as_of = datetime(2026, 12, 8, tzinfo=timezone.utc)

    with pytest.raises(TimeoutError, match="exceeded 30 seconds"):
        monitor._run_retraining(
            "engine",
            as_of=as_of,
            device_id="tank-01",
            params_path="/app/params.yaml",
            reason={},
            timeout_seconds=30,
        )

    assert finalized == [{"as_of": as_of, "error": "retraining exceeded 30 seconds"}]
    assert dispatched == ["engine"]


def test_monitor_poll_interval_and_timeout_are_configured():
    params = monitor._load_params("params.yaml")

    assert params["monitoring"]["poll_seconds"] == 60
    assert params["retrain"]["timeout_seconds"] == 1800


def test_daily_check_is_due_only_after_configured_data_time_interval():
    class Connection:
        last_check = None

        def execute(self, query, params):
            if "SELECT max(time)" in str(query):
                return SimpleNamespace(scalar_one_or_none=lambda: self.last_check)
            self.last_check = params["time"]
            return SimpleNamespace()

    class Engine:
        def __init__(self):
            self.connection = Connection()

        @contextmanager
        def connect(self):
            yield self.connection

        @contextmanager
        def begin(self):
            yield self.connection

    engine = Engine()
    result = monitor.RollingMAE(6, "v1", 100, 2.5)
    as_of = datetime(2026, 12, 8, tzinfo=timezone.utc)

    assert monitor._daily_check_due(
        engine,
        device_id="tank-01",
        as_of=as_of,
        result=result,
        check_interval=timedelta(days=1),
    )
    engine.connection.last_check = as_of
    assert not monitor._daily_check_due(
        engine,
        device_id="tank-01",
        as_of=as_of + timedelta(hours=12),
        result=result,
        check_interval=timedelta(days=1),
    )
    assert monitor._daily_check_due(
        engine,
        device_id="tank-01",
        as_of=as_of + timedelta(days=1),
        result=result,
        check_interval=timedelta(days=1),
    )


def test_daily_monitor_uses_drift_as_diagnostic_and_mae_as_retrain_trigger(monkeypatch):
    as_of = datetime(2026, 12, 8, tzinfo=timezone.utc)
    persisted = []
    alerts = []
    retrain_calls = []

    class QueryResult:
        def __init__(self, value=None, rows=None):
            self.value = value
            self.rows = rows or []

        def mappings(self):
            return self

        def all(self):
            return self.rows

        def scalar_one(self):
            return self.value

        def scalar_one_or_none(self):
            return self.value

    class Connection:
        def execute(self, query, _params=None):
            query_text = str(query)
            if "SELECT time, value" in query_text:
                return QueryResult(
                    rows=[
                        {
                            "time": as_of - timedelta(days=1),
                            "value": 3.2,
                        }
                    ]
                )
            if "SELECT max(" in query_text:
                return QueryResult()
            return QueryResult(value=0)

    class Engine:
        @contextmanager
        def connect(self):
            yield Connection()

    bundle = ForecastBundle(
        model=None,
        horizon="6h",
        feature_cols=[],
        profile=pd.DataFrame(),
        model_name="wlm-forecast-6h",
    )
    monkeypatch.setattr(monitor, "_daily_check_due", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        monitor,
        "_load_served_model",
        lambda _version: (bundle, 2.0, "model-sha256"),
    )
    monkeypatch.setattr(
        monitor,
        "_analyze_drift",
        lambda *_args, **_kwargs: DriftResult(0.75, 6, 8),
    )
    monkeypatch.setattr(
        monitor,
        "_persist_daily_metrics",
        lambda *_args, **kwargs: persisted.append(kwargs),
    )
    monkeypatch.setattr(
        monitor,
        "_queue_drift_alert",
        lambda *_args, **kwargs: alerts.append(("drift", kwargs)),
    )
    monkeypatch.setattr(
        monitor,
        "_queue_alert",
        lambda *_args, **kwargs: alerts.append(("performance", kwargs)),
    )
    monkeypatch.setattr(monitor, "dispatch_pending_alerts", lambda _engine: None)
    monkeypatch.setattr(
        monitor,
        "_run_retraining",
        lambda *_args, **kwargs: retrain_calls.append(kwargs),
    )
    params = {
        "monitoring": {
            "drift_share_warn": 0.5,
            "drift_window_days": 7,
            "drift_min_rows": 96,
        },
        "retrain": {
            "check_every": "1d",
            "consecutive_checks": 2,
            "timeout_seconds": 1800,
        },
    }

    monitor._evaluate_daily_policy(
        Engine(),
        device_id="tank-01",
        as_of=as_of,
        params=params,
        current=monitor.RollingMAE(6, "v1", 100, 3.5),
        params_path="/app/params.yaml",
    )

    assert persisted[0]["drift"] == DriftResult(0.75, 6, 8)
    assert [kind for kind, _ in alerts] == ["drift", "performance"]
    assert retrain_calls[0]["reason"]["drift_share"] == 0.75


def test_scheduler_registers_monitor_job_with_configured_data_time_poll(monkeypatch):
    instances = []

    class FakeScheduler:
        def __init__(self, *, timezone):
            self.jobs = []
            instances.append(self)

        def add_job(self, function, trigger, **options):
            self.jobs.append((function, trigger, options))

        def start(self):
            pass

    monkeypatch.setattr(scheduler, "BlockingScheduler", FakeScheduler)
    monkeypatch.setenv("CLOCK_MODE", "data")
    monkeypatch.setenv("PARAMS_PATH", "params.yaml")
    monkeypatch.setenv("PREDICT_POLL_SECONDS", "5")

    scheduler.main()

    monitor_job = next(job for job in instances[0].jobs if job[2]["id"] == "monitor")
    assert monitor_job[0] is monitor.monitor_job
    assert monitor_job[1] == "interval"
    assert monitor_job[2]["seconds"] == 60
    assert monitor_job[2]["max_instances"] == 1


def test_drift_uses_training_reference_and_recent_data_time_window(monkeypatch, tmp_path):
    as_of = pd.Timestamp("2026-12-08T00:00:00Z")
    times = pd.date_range(as_of - pd.Timedelta(days=14), as_of, freq="min")
    raw = pd.DataFrame(
        {
            "device_id": "tank-01",
            "ts": times,
            "level_pct": 50 + np.sin(np.arange(len(times)) / 100),
            "volume_l": 1000 + np.sin(np.arange(len(times)) / 100) * 20,
            "pump_on": False,
            "sensor_ok": True,
        }
    )
    profile = pd.DataFrame(
        [
            {
                "local_hour": hour,
                "is_weekend": weekend,
                "expected_outflow_lph": 10.0,
            }
            for hour in range(24)
            for weekend in (False, True)
        ]
    )
    reference = pd.DataFrame({column: np.arange(100, dtype=float) for column in DRIFT_FEATURES})
    bundle = ForecastBundle(
        model=None,
        horizon="6h",
        feature_cols=[],
        profile=profile,
        model_name="wlm-forecast-6h",
        metadata={
            "reference_manifest": {
                "sha256": "reference-sha256",
                "rows": 100,
                "feature_schema": list(DRIFT_FEATURES),
                "training_window": {
                    "start_inclusive": "2026-07-08T00:00:00+00:00",
                    "end_exclusive": "2026-09-09T00:00:00+00:00",
                },
            }
        },
        reference_features=reference,
    )
    observed = {}
    monkeypatch.setattr(monitor.pd, "read_sql", lambda *_args, **_kwargs: raw)

    class Engine:
        @contextmanager
        def connect(self):
            yield object()

    feature_results = tuple(
        FeatureDriftResult(
            feature=column,
            test_method="Wasserstein distance (normed)",
            statistic=0.2 if index < 2 else 0.05,
            threshold=0.1,
            drift_detected=index < 2,
        )
        for index, column in enumerate(DRIFT_FEATURES)
    )
    expected_drift = DriftResult(0.25, 2, 8, feature_results)

    def run_drift(current, reference_features, *, report_path):
        observed.update(current=current, reference=reference_features, report_path=report_path)
        return expected_drift

    monkeypatch.setattr(monitor, "run_data_drift", run_drift)
    monkeypatch.setenv("EVIDENTLY_REPORT_DIR", str(tmp_path))

    result = monitor._analyze_drift(
        Engine(),
        device_id="tank-01",
        as_of=as_of.to_pydatetime(),
        bundle=bundle,
        model_sha256="loaded-model-sha256",
        window_days=7,
        min_rows=96,
    )

    assert result == expected_drift
    assert list(observed["current"].columns) == list(DRIFT_FEATURES)
    assert len(observed["current"]) == 672
    pd.testing.assert_frame_equal(observed["reference"], reference)
    assert str(observed["report_path"]).startswith(str(tmp_path))
    sidecar = json.loads(Path(observed["report_path"]).with_suffix(".json").read_text())
    assert sidecar["model"] == {
        "name": "wlm-forecast-6h",
        "version": "1",
        "sha256": "loaded-model-sha256",
    }
    assert sidecar["reference"]["manifest"]["sha256"] == "reference-sha256"
    assert sidecar["comparison"]["start_exclusive"] == "2026-12-01T00:00:00+00:00"
    assert sidecar["comparison"]["end_inclusive"] == "2026-12-08T00:00:00+00:00"
    assert sidecar["comparison"]["rows"] == 672
    assert len(sidecar["result"]["feature_results"]) == 8
    assert sum(item["drift_detected"] for item in sidecar["result"]["feature_results"]) == 2
