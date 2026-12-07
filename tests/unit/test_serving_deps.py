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
