"""Test real local MQTT → Node-RED → TimescaleDB. Use a disposable stack."""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import paho.mqtt.publish as mqtt
import psycopg
import pytest

pytestmark = pytest.mark.stack


def test_duplicate_quarantine_and_new_row_latency():
    device = f"check-{uuid4().hex[:12]}"
    topic = f"{os.environ['MQTT_TOPIC_PREFIX']}/{device}/telemetry"
    payload = json.loads(Path("schemas/examples/valid_midlevel.json").read_text())
    with psycopg.connect(
        host="127.0.0.1",
        port=int(os.getenv("POSTGRES_HOST_PORT", "5433")),
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        autocommit=True,
    ) as db:
        payload.update(
            device_id=device,
            source="replay",
            ts=datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        )
        started = time.monotonic()
        mqtt.multiple(
            [
                (topic, json.dumps(row), 1, False)
                for row in (
                    payload,
                    payload,
                    dict(payload, level_pct=70),
                    dict(payload, schema_version=3),
                )
            ],
            hostname="127.0.0.1",
            port=int(os.getenv("MQTT_HOST_PORT", "1883")),
            auth=dict(
                username=os.environ["MQTT_USER_REPLAY"], password=os.environ["MQTT_PASS_REPLAY"]
            ),
        )
        while time.monotonic() - started <= 5:
            rows = db.execute(
                "SELECT count(*),max(ingested_at-time) FROM measurements WHERE device_id=%s",
                (device,),
            ).fetchone()
            bad = db.execute(
                "SELECT count(*) FROM invalid_messages WHERE topic=%s", (topic,)
            ).fetchone()
            if rows[0] and bad[0] >= 2:
                break
            time.sleep(0.05)
        assert rows[0] == 1 and bad[0] == 2
        assert 0 <= rows[1].total_seconds() <= 5
