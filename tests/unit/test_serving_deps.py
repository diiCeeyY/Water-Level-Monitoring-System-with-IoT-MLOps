from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd


def test_fetch_recent_telemetry_uses_timescale_time_column(monkeypatch, tmp_path):
    import sqlalchemy

    from wlm.serving.deps import Settings, fetch_recent_telemetry

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    class Engine:
        def connect(self):
            return Connection()

    captured: dict[str, object] = {}

    def fake_read_sql(query, connection, *, params):
        captured["query"] = str(query)
        captured["params"] = params
        return pd.DataFrame(
            {
                "ts": pd.date_range("2026-01-01", periods=100, freq="15min", tz="UTC"),
                "device_id": "tank-01",
            }
        )

    monkeypatch.setattr(sqlalchemy, "create_engine", lambda *args, **kwargs: Engine())
    monkeypatch.setattr(pd, "read_sql", fake_read_sql)
    settings = Settings(
        POSTGRES_USER="test",
        POSTGRES_PASSWORD="test",
        POSTGRES_DB="test",
        POSTGRES_HOST="timescaledb",
        POSTGRES_PORT=5432,
        DATA_FALLBACK_PATH=str(tmp_path / "missing.parquet"),
    )

    result = fetch_recent_telemetry(
        "tank-01",
        as_of=datetime(2026, 1, 2, tzinfo=timezone.utc),
        settings=settings,
    )

    query = str(captured["query"])
    assert "SELECT time AS ts" in query
    assert "AND time >= :start_time" in query
    assert "AND time <= :target_time" in query
    assert len(result) == 100


def test_empty_fallback_window_cannot_substitute_future_or_stale_readings(monkeypatch, tmp_path):
    import sqlalchemy

    from wlm.serving.deps import Settings, fetch_recent_telemetry

    def offline(*args, **kwargs):
        raise ConnectionError("offline fixture")

    monkeypatch.setattr(sqlalchemy, "create_engine", offline)
    path = tmp_path / "readings.parquet"
    cutoff = pd.Timestamp("2031-05-15T00:00:00Z")
    pd.DataFrame(
        {
            "device_id": ["tank-01", "tank-01", "other"],
            "ts": [cutoff - pd.Timedelta(days=9), cutoff + pd.Timedelta(minutes=1), cutoff],
        }
    ).to_parquet(path)
    settings = Settings(_env_file=None, DATA_FALLBACK_PATH=str(path))
    assert fetch_recent_telemetry("tank-01", cutoff, settings=settings).empty
    allowed = fetch_recent_telemetry("tank-01", cutoff + pd.Timedelta(minutes=1), settings=settings)
    assert allowed.ts.tolist() == [cutoff + pd.Timedelta(minutes=1)]


def test_short_live_window_takes_priority_over_parquet(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import sqlalchemy

    from wlm.serving.deps import Settings, fetch_recent_telemetry

    cutoff = pd.Timestamp("2031-05-15T00:00:00Z")
    live = pd.DataFrame(
        {"ts": pd.date_range(end=cutoff, periods=60, freq="min"), "device_id": "tank-01"}
    )
    monkeypatch.setattr(
        sqlalchemy, "create_engine", lambda *a, **k: SimpleNamespace(connect=nullcontext)
    )
    monkeypatch.setattr(pd, "read_sql", lambda *a, **k: live.copy())
    path = tmp_path / "fallback.parquet"
    live.head(1).to_parquet(path)
    settings = Settings(_env_file=None, DATA_FALLBACK_PATH=str(path))
    actual = fetch_recent_telemetry("tank-01", cutoff, settings=settings)
    assert len(actual) == len(live)


def test_latest_window_uses_one_boundary_and_excludes_partial_bucket(monkeypatch, tmp_path):
    import sqlalchemy

    from wlm.serving.deps import Settings, fetch_recent_telemetry
    from wlm.serving.service import _completed_window

    def offline(*args, **kwargs):
        raise ConnectionError("offline fixture")

    monkeypatch.setattr(sqlalchemy, "create_engine", offline)
    end = pd.Timestamp("2031-05-15T12:00:00Z")
    times = pd.date_range(end - pd.Timedelta(days=8), end + pd.Timedelta(minutes=3), freq="min")
    path = tmp_path / "readings.parquet"
    readings = pd.DataFrame(
        dict(
            ts=times,
            device_id="tank-01",
            level_pct=65.0,
            volume_l=765.0,
            sensor_ok=True,
            pump_on=False,
        )
    )
    readings.loc[readings.ts > end, "level_pct"] = 10
    readings.loc[readings.ts != end].to_parquet(path)
    settings = Settings(_env_file=None, DATA_FALLBACK_PATH=str(path))
    raw = fetch_recent_telemetry("tank-01", settings=settings)
    used, grid = _completed_window(raw, "tank-01", None)
    assert grid.time.iloc[-1] == end
    assert used.ts.max() == end - pd.Timedelta(minutes=1)
    assert grid.level.iloc[-1] == 65
