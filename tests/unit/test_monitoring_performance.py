from __future__ import annotations

from contextlib import contextmanager

import pandas as pd
import pytest

from wlm.monitoring import performance


def _errors(rows: list[tuple[str, int, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=["target_time", "horizon_h", "model_version", "abs_error"],
    )


def test_calculate_rolling_mae_filters_window_and_future_and_groups_models():
    as_of = pd.Timestamp("2026-12-08T12:00:00Z")
    errors = _errors(
        [
            ("2026-12-06T12:00:00Z", 6, "v1", 99.0),
            ("2026-12-07T10:00:00Z", 6, "v1", 1.0),
            ("2026-12-08T10:00:00Z", 6, "v1", 3.0),
            ("2026-12-08T13:00:00Z", 6, "v1", 99.0),
            ("2026-12-08T11:00:00Z", 24, "v2", 2.0),
            ("2026-12-08T11:30:00Z", 24, "v2", 4.0),
        ]
    )

    results = performance.calculate_rolling_mae(
        errors,
        as_of=as_of,
        window_h=48,
        min_points=2,
    )

    assert results == [
        performance.RollingMAE(6, "v1", 2, 2.0),
        performance.RollingMAE(24, "v2", 2, 3.0),
    ]


def test_calculate_rolling_mae_does_not_report_below_minimum_points():
    errors = _errors(
        [
            ("2026-12-08T10:00:00Z", 6, "v1", 1.0),
            ("2026-12-08T11:00:00Z", 6, "v1", 3.0),
        ]
    )

    results = performance.calculate_rolling_mae(
        errors,
        as_of=pd.Timestamp("2026-12-08T12:00:00Z"),
        min_points=3,
    )

    assert results == [performance.RollingMAE(6, "v1", 2, None)]


@pytest.mark.parametrize(
    ("window_h", "min_points"),
    [(0, 1), (-1, 1), (48, 0), (48, -1)],
)
def test_calculate_rolling_mae_rejects_invalid_thresholds(window_h, min_points):
    with pytest.raises(ValueError):
        performance.calculate_rolling_mae(
            _errors([]),
            as_of=pd.Timestamp("2026-12-08T12:00:00Z"),
            window_h=window_h,
            min_points=min_points,
        )


def test_update_rolling_mae_persists_only_metrics_with_enough_samples(monkeypatch):
    class Connection:
        def __init__(self):
            self.writes = []

        def execute(self, query, params):
            self.writes.append(params)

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
    monkeypatch.setattr(
        performance.pd,
        "read_sql",
        lambda query, connection, params: _errors(
            [
                ("2026-12-08T10:00:00Z", 6, "v1", 1.0),
                ("2026-12-08T11:00:00Z", 6, "v1", 3.0),
                ("2026-12-08T10:00:00Z", 24, "v2", 5.0),
            ]
        ),
    )

    results = performance.update_rolling_mae(
        engine,
        device_id="tank-01",
        as_of=pd.Timestamp("2026-12-08T12:00:00Z"),
        min_points=2,
    )

    assert results == [
        performance.RollingMAE(6, "v1", 2, 2.0),
        performance.RollingMAE(24, "v2", 1, None),
    ]
    assert len(engine.connection.writes) == 1
    assert engine.connection.writes[0]["metric"] == "mae_6h_rolling"
    assert engine.connection.writes[0]["value"] == 2.0
    assert engine.connection.writes[0]["model_version"] == "v1"
