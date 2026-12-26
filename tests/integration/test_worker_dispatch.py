"""Disposable TimescaleDB. All HTTP requests use in-memory transports."""

import json
import secrets
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import URL, create_engine, text

from wlm.alerts import engine as alerts
from wlm.worker import jobs

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def db():
    password = secrets.token_hex(20)

    def docker(*args, sql=None):
        return subprocess.run(
            ["docker", *args], input=sql, capture_output=True, text=True, check=True, timeout=90
        ).stdout.strip()

    cid = docker(
        "run",
        "--rm",
        "-d",
        "--pull=missing",
        "-p",
        "127.0.0.1::5432",
        "-e",
        "POSTGRES_PASSWORD=" + password,
        "timescale/timescaledb:2.17.2-pg17",
    )
    assert len(cid) == 64 and cid.isalnum()
    try:
        for _ in range(60):
            try:
                docker("exec", cid, "pg_isready", "-h", "127.0.0.1", "-U", "postgres")
                break
            except subprocess.CalledProcessError:
                time.sleep(1)
        else:
            pytest.fail("Disposable database did not start")
        folder = ROOT / "infra/timescaledb/init"
        sql = "\n".join(
            (folder / name).read_text(encoding="utf8")
            for name in (
                "001_schema.sql",
                "002_roles.sql",
                "003_ground_truth_events.sql",
                "006_model_outputs.sql",
            )
        )
        sql += """
        INSERT INTO measurements(time,device_id,seq,level_pct,volume_l,distance_cm,
                                 pump_on,sensor_ok,source)
        VALUES ('2037-01-01T00:00Z','tank-01',1,55,648,82.5,false,true,'synthetic');
        """
        docker(
            "exec",
            "-i",
            "-e",
            "DB_PASS_INGEST=" + secrets.token_hex(20),
            "-e",
            "DB_PASS_ML=" + password,
            cid,
            "psql",
            "-U",
            "postgres",
            "-v",
            "ON_ERROR_STOP=1",
            sql=sql,
        )
        port = int(docker("port", cid, "5432/tcp").rsplit(":", 1)[1])
        engine = create_engine(
            URL.create(
                "postgresql+psycopg",
                username="wlm_ml",
                password=password,
                host="127.0.0.1",
                port=port,
                database="postgres",
            )
        )
        try:
            yield engine
        finally:
            engine.dispose()
    finally:
        docker("rm", "-f", cid)


def inference(request):
    payload = json.loads(request.content)
    assert payload["device_id"] == "tank-01"
    stamp = payload["as_of"]
    if request.url.path == "/v1/anomaly":
        return httpx.Response(
            200,
            json=dict(
                as_of=stamp,
                anomaly_score=0.1,
                is_anomaly=False,
                diagnosis="normal",
                features={},
                threshold=0.8,
                version="fixture",
            ),
        )
    assert request.url.path == "/v1/forecast"
    forecasts = [
        dict(horizon_h=h, target_time=t, pred_level_pct=v, model="fixture", version="1")
        for h, t, v in [(6, "2037-01-01T06:00Z", 20), (24, "2037-01-02T00:00Z", 5)]
    ]
    return httpx.Response(
        200,
        json=dict(
            as_of=stamp,
            level_now_pct=55,
            forecasts=forecasts,
            autonomy=dict(critical_pct=15, profile_h=60, rate_h=60, forecast_eta_h=12),
            data_quality=dict(low_confidence=False),
        ),
    )


def test_watchdog_overlap_during_prediction(db, monkeypatch, caplog):
    caplog.set_level("INFO", logger="wlm.alerts.engine")
    monkeypatch.setenv("DEVICE_ID", "tank-01")
    monkeypatch.setenv("API_BASE_URL", "https://fixture.invalid")
    monkeypatch.setattr(jobs, "_engine", lambda: db)
    monkeypatch.setattr(
        jobs,
        "httpx",
        SimpleNamespace(
            Client=lambda **kw: httpx.Client(transport=httpx.MockTransport(inference), **kw)
        ),
    )
    monkeypatch.setattr(
        alerts.TelegramConfig,
        "from_environment",
        lambda: alerts.TelegramConfig("fixture", "fixture", True),
    )
    calls = []

    def receive(request):
        calls.append(json.loads(request.content)["text"])
        mid = 100 + len(calls)
        if len(calls) == 1:
            # A separate connection sees the pending row before the first ACK.
            jobs.watchdog_job()
        return httpx.Response(200, json={"ok": True, "result": {"message_id": mid}})

    sender = alerts.TelegramSender
    with httpx.Client(transport=httpx.MockTransport(receive)) as client:
        monkeypatch.setattr(alerts, "TelegramSender", lambda config: sender(config, client=client))
        assert jobs.predict_job() == 1
        jobs.watchdog_job()
    with db.connect() as conn:
        row = conn.execute(
            text("SELECT id,alert_type,notified,telegram_message_id FROM alerts")
        ).one()
        assert conn.execute(text("SELECT count(*) FROM forecasts")).scalar_one() == 2
    assert row.alert_type == "LEVEL_LOW_PREDICTED"
    assert len(calls) == 1
    assert "LEVEL LOW PREDICTED" in calls[0]
    assert row.notified and row.telegram_message_id == 101
    assert f"alert_decision alert_id={row.id}" in caplog.text
    assert f"telegram_api_ack alert_id={row.id} telegram_message_id=101" in caplog.text


@pytest.mark.parametrize("size", [1, 6])
def test_retry_after_rejection_and_overlapping_dispatch(db, monkeypatch, size):
    with db.begin() as conn:
        conn.execute(
            text("""
            INSERT INTO alerts (time,device_id,alert_type,severity,message)
            SELECT now(),'tank-'||i,'LEVEL_LOW_PREDICTED','warning','fixture'
            FROM generate_series(1,:size) i
        """),
            {"size": size},
        )
    monkeypatch.setattr(
        alerts.TelegramConfig,
        "from_environment",
        lambda: alerts.TelegramConfig("fixture", "fixture", True),
    )
    requests = []

    def receive(request):
        requests.append(json.loads(request.content)["text"])
        if len(requests) == 1:
            return httpx.Response(400, json={"ok": False})
        if len(requests) == 2:
            assert alerts.dispatch_pending_alerts(db) == 0
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 901}})

    sender = alerts.TelegramSender
    with httpx.Client(transport=httpx.MockTransport(receive)) as client:
        monkeypatch.setattr(alerts, "TelegramSender", lambda config: sender(config, client=client))
        assert alerts.dispatch_pending_alerts(db) == 0
        with db.connect() as conn:
            assert (
                conn.scalar(
                    text(
                        "SELECT count(*) FROM alerts WHERE NOT notified "
                        "AND telegram_message_id IS NULL"
                    )
                )
                == size
            )
            assert (
                conn.scalar(
                    text(
                        "SELECT count(*) FROM pg_locks WHERE locktype='advisory' "
                        "AND granted AND pid IN (SELECT pid FROM pg_stat_activity "
                        "WHERE usename='wlm_ml')"
                    )
                )
                == 0
            )
        assert alerts.dispatch_pending_alerts(db) == size
        assert alerts.dispatch_pending_alerts(db) == 0
    assert len(requests) == 2 and requests[0] == requests[1]
    assert requests[1].count("LEVEL LOW PREDICTED") == size
    with db.connect() as conn:
        assert (
            conn.scalar(
                text("SELECT count(*) FROM alerts WHERE notified AND telegram_message_id=901")
            )
            == size
        )


def test_alert_insert_failure_does_not_skip_forecast_on_retry(db, monkeypatch):
    """A transient database error must leave the prediction tick retryable."""
    from sqlalchemy import event
    from sqlalchemy.exc import DBAPIError

    monkeypatch.setenv("DEVICE_ID", "tank-01")
    monkeypatch.setenv("API_BASE_URL", "https://fixture.invalid")
    monkeypatch.setattr(jobs, "_engine", lambda: db)
    monkeypatch.setattr(
        jobs,
        "httpx",
        SimpleNamespace(
            Client=lambda **kw: httpx.Client(transport=httpx.MockTransport(inference), **kw)
        ),
    )
    monkeypatch.setattr(
        alerts.TelegramConfig, "from_environment", lambda: alerts.TelegramConfig("", "", False)
    )

    def fail_insert(conn, cursor, statement, parameters, context, executemany):
        if "INSERT INTO alerts" in statement:
            cursor.execute("SELECT 1/0")

    def counts():
        with db.connect() as conn:
            return conn.execute(
                text("""
                SELECT (SELECT count(*) FROM forecasts),
                       (SELECT count(*) FROM anomaly_scores),
                       (SELECT count(*) FROM monitoring_metrics),
                       (SELECT count(*) FROM alerts)
            """)
            ).one()

    event.listen(db, "before_cursor_execute", fail_insert)
    try:
        with pytest.raises(DBAPIError, match="division by zero"):
            jobs.predict_job()
    finally:
        event.remove(db, "before_cursor_execute", fail_insert)

    failed_state = tuple(counts())
    retried = jobs.predict_job()
    assert (failed_state, retried) == ((0, 0, 0, 0), 1)
    assert jobs.predict_job() == 0
    assert tuple(counts()) == (2, 1, 3, 1)
    with db.connect() as conn:
        assert conn.execute(text("SELECT alert_type, notified FROM alerts")).one() == (
            "LEVEL_LOW_PREDICTED",
            False,
        )


def test_missing_telemetry_bucket_does_not_block_later_forecast(db, monkeypatch):
    import pandas as pd

    seen = []
    gap = pd.Timestamp("2036-12-31T23:45:00Z")
    latest = gap + pd.Timedelta(minutes=15)

    def reply(request):
        stamp = pd.Timestamp(json.loads(request.content)["as_of"])
        seen.append((request.url.path, stamp))
        if stamp == gap:
            return httpx.Response(409, json={"detail": {"reason": "missing_bucket"}})
        return inference(request)

    monkeypatch.setenv("DEVICE_ID", "tank-01")
    monkeypatch.setenv("TELEGRAM_ENABLED", "false")
    monkeypatch.setattr(jobs, "_engine", lambda: db)
    monkeypatch.setattr(jobs, "due_data_times", lambda *a, **kw: [gap, latest])
    monkeypatch.setattr(
        jobs,
        "httpx",
        SimpleNamespace(
            Client=lambda **kw: httpx.Client(transport=httpx.MockTransport(reply), **kw)
        ),
    )
    assert jobs.predict_job() == 1
    assert seen == [
        ("/v1/forecast", gap),
        ("/v1/forecast", latest),
        ("/v1/anomaly", latest),
    ]
    with db.connect() as connection:
        assert connection.execute(
            text("SELECT DISTINCT made_at FROM forecasts")
        ).scalars().all() == [latest.to_pydatetime()]
