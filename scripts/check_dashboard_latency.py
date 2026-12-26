"""Browser and MQTT integration checks for the disposable Grafana fixture."""

import argparse
import json
import math
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import paho.mqtt.client as mqtt
import psycopg
from dashboard_fixture import compose, seed, setup
from playwright.sync_api import sync_playwright
from psycopg.rows import dict_row


def open_dashboard(browser, env):
    base = "http://127.0.0.1:" + env["GRAFANA_HOST_PORT"]
    page = browser.new_page(viewport={"width": 1680, "height": 1740}, timezone_id="UTC")
    response = page.request.post(
        base + "/login", data={"user": "admin", "password": env["GRAFANA_ADMIN_PASSWORD"]}
    )
    assert response.ok
    page.goto(
        base + "/d/wlm-main/water-level-monitoring?var-device=tank-01&from=now-48h&to=now",
        wait_until="domcontentloaded",
    )
    page.get_by_text("Current level", exact=True).first.wait_for(timeout=30000)
    return page


# Synthetic sensor changes for timing, not a consumption trajectory.
LEVELS = [31.2, 52.4, 71.6, 92.8, 67.3, 43.9, 32.1, 56.7, 75.4, 90.6, 68.1, 48.2]
SQL = """SELECT time,device_id,seq,level_pct,volume_l,pump_on,source,ingested_at
 FROM measurements WHERE device_id='tank-01' AND time=%s AND seq=%s"""
BUCKET = """SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY level_pct) AS median
 FROM measurements WHERE device_id='tank-01'
 AND time_bucket('15 minutes', time - interval '1 microsecond')
 = time_bucket('15 minutes', %s::timestamptz - interval '1 microsecond')"""
FIELDS = {
    "Level %",
    "Volume (L)",
    "Last message age (s)",
    "Messages/min",
    "history",
    "state",
    "pump_now",
    "alert",
    "Actual level",
    "Forecast +6 h",
    "Forecast +24 h",
    "Rate-based (h)",
    "Profile-based (h)",
    "Anomaly score",
    "Threshold",
}


def collect(page, latest, errors):
    def on_response(response):
        if "/api/ds/query" not in response.url:
            return
        try:
            request = response.request.post_data_json
            grouped = "time_bucket(" in request["queries"][0].get("rawSql", "")
            for value in response.json()["results"].values():
                if value.get("error"):
                    errors.append("Grafana query error")
                for frame in value.get("frames", []):
                    data = frame["data"]["values"]
                    if len(data) < 2 or not data[1]:
                        continue
                    field = frame["schema"]["fields"][1]["name"]
                    latest["history" if grouped and field == "Level %" else field] = (
                        data[0][-1],
                        data[1][-1],
                    )
        except Exception as e:
            errors.append(type(e).__name__)

    page.on("response", on_response)


def ready(latest, ts, level, volume, pump, median):
    if not FIELDS.issubset(latest):
        return False
    stamp = int(ts.timestamp() * 1000)
    return (
        latest["Level %"] == (stamp, level)
        and latest["Volume (L)"] == (stamp, volume)
        and latest["Actual level"] == (stamp, level)
        and latest["pump_now"] == (stamp, int(pump))
        and latest["state"] == (stamp // 60000 * 60000, "ON" if pump else "OFF")
        and latest["history"][0] == ((stamp + 899999) // 900000) * 900000
        and math.isclose(latest["history"][1], median, abs_tol=1e-6)
        and latest["Messages/min"][1] > 0
        and latest["Last message age (s)"][1] < 5
    )


def rendered(page, level, volume, pump):
    panels = page.locator("section").all_inner_texts()
    text = " ".join(panels)
    return (
        len(panels) == 11
        and any("Current pump" in t and ("ON" if pump else "OFF") in t for t in panels)
        and f"{level:.1f}%" in panels[0]
        and f"{math.floor(volume + 0.5)}L" in panels[1].replace(" ", "").replace(",", "")
        and not any(x in text for x in ["No data", "Query error", "Panel error"])
        and all(
            s in text
            for s in [
                "Isolated dashboard test",
                "Actual level",
                "Forecast +6 h",
                "Forecast +24 h",
                "Profile-based (h)",
                "Rate-based (h)",
                "Threshold",
            ]
        )
    )


def run(folder, out, levels=LEVELS):
    out.mkdir(parents=True, exist_ok=True)
    env = json.loads((folder / "fixture.json").read_text())["env"]
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="ui-check")
    client.username_pw_set("replay", env["MQTT_PASS_REPLAY"])
    client.connect("127.0.0.1", int(env["MQTT_HOST_PORT"]))
    client.loop_start()
    try:
        with (
            psycopg.connect(
                host="127.0.0.1",
                port=env["POSTGRES_HOST_PORT"],
                dbname="wlm",
                user="postgres",
                password=env["POSTGRES_PASSWORD"],
                row_factory=dict_row,
                autocommit=True,
            ) as db,
            sync_playwright() as p,
        ):
            browser = p.chromium.launch(headless=True)
            page = open_dashboard(browser, env)
            latest, errors = {}, []
            collect(page, latest, errors)
            page.wait_for_timeout(4600)
            print("Populated series", sorted(latest), flush=True)
            assert FIELDS.issubset(latest) and not errors and client.is_connected()
            assert (
                page.get_by_role(
                    "button",
                    name="Choose refresh time interval with current interval 2 seconds selected",
                ).count()
                == 1
            )
            page.screenshot(path=str(out / "before.png"))
            rows = []
            pump = False
            base_seq = int(time.time())
            start = time.perf_counter()
            for i, level in enumerate(levels):
                while time.perf_counter() < start + 5 * i:
                    page.wait_for_timeout(15)
                pump = level <= 35 or (pump and level < 90)
                volume = round(level * 11.78097, 1)
                ts = datetime.now(timezone.utc).replace(microsecond=0)
                seq = base_seq + i
                payload = dict(
                    schema_version=1,
                    device_id="tank-01",
                    ts=ts.isoformat().replace("+00:00", "Z"),
                    seq=seq,
                    distance_cm=round(165 - level * 1.5, 1),
                    level_pct=level,
                    volume_l=volume,
                    pump_on=pump,
                    sensor_ok=True,
                    rssi=-64,
                    source="synthetic",
                )
                raw = json.dumps(payload)
                latest.clear()
                published = datetime.now(timezone.utc).isoformat()
                t0 = time.perf_counter()
                msg = client.publish("wlm/ui-test/tank-01/telemetry", raw, qos=1)
                msg.wait_for_publish(timeout=2)
                assert msg.is_published()
                row = None
                while time.perf_counter() - t0 < 7:
                    row = db.execute(SQL, (ts, seq)).fetchone()
                    if row:
                        break
                    time.sleep(0.01)
                if not row:
                    raise RuntimeError("No matching measurement in SQL")
                sql_sec = time.perf_counter() - t0
                assert (
                    row["level_pct"] == level
                    and row["pump_on"] == pump
                    and row["volume_l"] == volume
                )
                median = db.execute(BUCKET, (ts,)).fetchone()["median"]
                visible = None
                while time.perf_counter() - t0 < 8:
                    page.wait_for_timeout(25)
                    if ready(latest, ts, level, volume, pump, median) and rendered(
                        page, level, volume, pump
                    ):
                        page.evaluate(
                            "() => new Promise(done=>requestAnimationFrame("
                            "()=>requestAnimationFrame(()=>done(true))))"
                        )
                        page.screenshot(path=str(out / f"publish-{i + 1:02}.png"))
                        visible = time.perf_counter() - t0
                        break
                if visible is None:
                    print(latest, page.locator("section").all_inner_texts()[:4], errors, flush=True)
                    page.screenshot(path=str(out / "failure.png"))
                    raise RuntimeError("No matching dashboard refresh within 8 seconds")
                print(i, level, volume, round(sql_sec, 3), round(visible, 3), flush=True)
                rows.append(
                    dict(
                        publish_utc=published,
                        payload=payload,
                        sql=row,
                        sql_observed_s=sql_sec,
                        dashboard_observed_s=visible,
                        history_median=median,
                        grafana=dict(latest),
                    )
                )

            browser.close()
            results = dict(
                test="isolated local synthetic MQTT, QoS 1",
                chrome=browser.version,
                dashboard="wlm-main",
                viewport=[1680, 1740],
                range_hours=48,
                timing="perf_counter before publish through DOM, two frames and screenshot",
                history="11 days of synthetic data. Last 72 hours scored using cached models.",
                alert="Display fixture only. No notification.",
                live_services=["mosquitto", "nodered", "timescaledb", "grafana"],
                refresh_s=2,
                sql=SQL,
                history_sql=BUCKET,
                samples=rows,
                median_s=statistics.median(r["dashboard_observed_s"] for r in rows),
                max_s=max(r["dashboard_observed_s"] for r in rows),
                max_sql_s=max(r["sql_observed_s"] for r in rows),
                query_errors=errors,
                passed=not errors and all(r["dashboard_observed_s"] <= 5 for r in rows),
            )
            (out / "latency.json").write_text(json.dumps(results, indent=2, default=str) + "\n")
            assert results["passed"]
    finally:
        client.disconnect()
        client.loop_stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="wlm-ui-") as tmp:
        fixture = setup(Path(tmp))
        try:
            compose(fixture, "up", "-d", "--wait", "--wait-timeout", "120")
            seed(fixture)
            run(fixture, args.output)
        finally:
            compose(fixture, "down", "--volumes")
