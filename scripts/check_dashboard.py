"""Measure a local MQTT publish through a real worker and a rendered Grafana dashboard.

Use only an isolated Compose project with DEVICE_ID=tank-screen.
Install Playwright and its Chromium browser in the development environment first.
"""

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import paho.mqtt.publish as mqtt
import pandas as pd
import psycopg
from dotenv import dotenv_values
from playwright.sync_api import sync_playwright

DEVICE = os.environ.get("DEVICE_ID", "tank-screen")
URL = "http://127.0.0.1:23000"
OUT = Path("reports/development")
PANELS = 'section[data-testid^="data-testid Panel header"]'


def seed(db, tick):
    # The final 15-minute interval is published through the broker. Earlier
    # rows supply lag features but are outside the dashboard's time range.
    start = tick - pd.Timedelta(days=8)
    db.execute(
        """
        INSERT INTO measurements (time,device_id,seq,distance_cm,level_pct,volume_l,
            pump_on,sensor_ok,source,ingested_at)
        SELECT t,%s,i,165-1.5*lvl,lvl,lvl*11.78097,i=11505,true,'synthetic',t
        FROM (SELECT %s::timestamptz + i*interval '1 minute' t, i,
                     68.0-52.0*i/11520.0 + 0.25*sin(i) lvl
              FROM generate_series(0,11505) i) readings
        ON CONFLICT DO NOTHING
        """,
        (DEVICE, start),
    )
    if db.execute(
        "SELECT count(*) FROM measurements WHERE device_id=%s AND time>=%s", (DEVICE, tick)
    ).fetchone()[0]:
        raise RuntimeError("A measurement already exists for this tick. Use a later quarter hour.")


def run(page, db, env, tick):
    response = page.request.post(
        URL + "/login", data={"user": "admin", "password": env["GRAFANA_ADMIN_PASSWORD"]}
    )
    if not response.ok:
        raise RuntimeError("Grafana login failed")
    start = int(tick.timestamp() * 1000)
    page.goto(
        URL
        + f"/d/wlm-main/water-level-monitoring?var-device={DEVICE}"
        + f"&from={start - 10000}&to={start + 90000000}&refresh=2s&kiosk"
    )
    panels = page.locator(PANELS)
    panels.nth(10).wait_for(state="visible")
    page.wait_for_timeout(3500)
    before = panels.all_inner_texts()
    print("before", before, flush=True)
    if len(before) != 11 or "No data" not in before[6] or "No data" not in before[9]:
        raise RuntimeError("Expected an empty output window before the publish")
    inputs = []
    for i in range(15):
        t = tick - pd.Timedelta(minutes=14 - i)
        pct = 15.4 - 0.1 * i
        row = dict(
            device_id=DEVICE,
            seq=11506 + i,
            ts=t.strftime("%Y-%m-%dT%H:%M:%SZ"),
            schema_version=1,
            source="replay",
            level_pct=round(pct, 1),
            distance_cm=round(165 - 1.5 * pct, 2),
            volume_l=round(11.78097 * pct, 1),
            pump_on=False,
            sensor_ok=True,
            rssi=-62,
        )
        inputs.append(
            (env["MQTT_TOPIC_PREFIX"] + f"/{DEVICE}/telemetry", json.dumps(row), 1, False)
        )
    utc = datetime.now(timezone.utc)
    begin = time.monotonic()
    mqtt.multiple(
        inputs,
        hostname="127.0.0.1",
        port=21883,
        auth={"username": env["MQTT_USER_REPLAY"], "password": env["MQTT_PASS_REPLAY"]},
    )
    seen = {}
    inserted = None
    while time.monotonic() - begin < 15:
        if (
            inserted is None
            and db.execute(
                "SELECT count(*) FROM measurements WHERE device_id=%s AND time=%s", (DEVICE, tick)
            ).fetchone()[0]
        ):
            inserted = time.monotonic() - begin
        states = panels.evaluate_all("""els=>els.map(e=>({
           text:e.innerText,
           drawn:[...e.querySelectorAll('canvas')].some(c=>c.width>0 && c.height>0),
           error:e.querySelector('[aria-label="Panel status"]')!==null
        }))""")
        for i, item in enumerate(states):
            text = item["text"]
            if (
                item["error"]
                or text == before[i]
                or any(
                    x in text.lower()
                    for x in ("no data", "no time", "does not have", "error", "loading")
                )
            ):
                continue
            if i == 0 and not re.search(r"\b14(?:\.0+)?\s*%", text):
                continue
            if i == 1 and "165" not in text and "164.9" not in text:
                continue
            if i == 2 and not re.search(r"\b\d+(?:\.\d+)?\s*(?:ms|s)\b", text):
                continue
            if i == 3 and "15" not in text:
                continue
            if i == 6 and "LEVEL_CRITICAL" not in text:
                continue
            if i == 7 and not all(f"Forecast +{h} h" in text for h in (6, 24)):
                continue
            if i == 10 and "OFF" not in text:
                continue
            if i in (4, 5, 7, 8, 9) and not item["drawn"]:
                continue
            seen.setdefault(before[i].splitlines()[0], time.monotonic() - begin)
        if len(seen) == 11:
            break
        page.wait_for_timeout(40)
    page.evaluate(
        "()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(true))))"
    )
    page.screenshot(path=str(OUT / "dashboard.png"))
    captured = time.monotonic() - begin
    counts = db.execute(
        """SELECT
        (SELECT count(*) FROM measurements WHERE device_id=%(d)s
            AND time>%(start)s AND time<=%(t)s),
        (SELECT count(DISTINCT horizon_h) FROM forecasts WHERE device_id=%(d)s AND made_at=%(t)s),
        (SELECT count(*) FROM anomaly_scores WHERE device_id=%(d)s AND time=%(t)s),
        (SELECT count(*) FROM monitoring_metrics WHERE device_id=%(d)s
            AND time=%(t)s AND metric LIKE 'autonomy%%'),
        (SELECT count(*) FROM alerts WHERE device_id=%(d)s
            AND time=%(t)s AND alert_type='LEVEL_CRITICAL')
    """,
        dict(d=DEVICE, t=tick, start=tick - pd.Timedelta(minutes=15)),
    ).fetchone()
    print(states, counts, flush=True)
    report = dict(
        scope="Local replay, real broker, Node-RED, database, worker, FastAPI and Chromium",
        published_utc=utc.isoformat(),
        data_time=tick.isoformat(),
        device=DEVICE,
        database_seconds=inserted,
        first_visible_seconds=seen,
        screenshot_seconds=captured,
        rows=dict(
            zip(
                ["measurements", "horizons", "anomaly", "autonomy", "critical"], counts, strict=True
            )
        ),
        passed=len(seen) == 11
        and captured <= 5
        and inserted is not None
        and counts[:3] == (15, 2, 1)
        and counts[3] >= 2
        and counts[4] >= 1,
    )
    (OUT / "dashboard.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise SystemExit(1)


def main():
    if not re.fullmatch(r"tank-screen[0-9]*", DEVICE):
        raise ValueError("Use an isolated tank-screen device")
    OUT.mkdir(exist_ok=True, parents=True)
    env = dotenv_values(".env")
    tick = pd.Timestamp.now(tz="UTC").floor("15min")
    with psycopg.connect(
        host="127.0.0.1",
        port=25433,
        user=env["POSTGRES_USER"],
        password=env["POSTGRES_PASSWORD"],
        dbname=env["POSTGRES_DB"],
        autocommit=True,
    ) as db:
        seed(db, tick)
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1680, "height": 2100}, timezone_id="UTC")
            run(page, db, env, tick)
            browser.close()


if __name__ == "__main__":
    main()
