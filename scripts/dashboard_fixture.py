"""Build a throwaway loopback-only test stack using tracked configuration."""

import json
import os
import secrets
import shutil
import socket
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def compose(folder, *args):
    meta = json.loads((folder / "fixture.json").read_text())
    project = meta["project"]
    if not project.startswith("wlm-ui-test-") or folder.name != project:
        raise ValueError("invalid fixture")
    subprocess.run(
        ["docker", "compose", "--project-name", project, "-f", "stack.yml", *args],
        cwd=folder,
        env={**os.environ, **meta["env"]},
        check=True,
    )


def setup(parent):
    project = "wlm-ui-test-" + secrets.token_hex(5)
    folder = parent / project
    folder.mkdir(parents=True)
    print(folder, flush=True)
    files = subprocess.check_output(
        [
            "git",
            "ls-files",
            "config/tank.yaml",
            "infra/grafana",
            "infra/nodered",
            "infra/mosquitto",
            "infra/timescaledb/init",
            "schemas/examples",
        ],
        cwd=ROOT,
        text=True,
    )
    for name in files.splitlines():
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    env = {
        k: secrets.token_hex(18)
        for k in [
            "POSTGRES_PASSWORD",
            "DB_PASS_INGEST",
            "DB_PASS_ML",
            "DB_PASS_GRAFANA",
            "MLFLOW_DB_PASSWORD",
            "GRAFANA_ADMIN_PASSWORD",
            "NODERED_CREDENTIAL_SECRET",
            "MQTT_PASS_HEALTHCHECK",
            "MQTT_PASS_NODERED",
            "MQTT_PASS_REPLAY",
        ]
    }
    env.update(POSTGRES_USER="postgres", POSTGRES_DB="wlm", MQTT_TOPIC_PREFIX="wlm/ui-test")
    for key in ["POSTGRES", "MQTT", "NODERED", "GRAFANA"]:
        env[key + "_HOST_PORT"] = str(free_port())
    cfg = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    cfg["name"] = project
    cfg["services"] = {
        k: cfg["services"][k] for k in ("timescaledb", "mosquitto", "nodered", "grafana")
    }
    cfg["volumes"] = {k: None for k in ("pgdata", "mosquitto-data", "nodered-data", "grafana-data")}
    for service in cfg["services"].values():
        service["restart"] = "no"
        assert all(p.startswith("127.0.0.1:") for p in service["ports"])
    node = cfg["services"]["nodered"]
    node.pop("build")
    node["image"] = os.getenv("WLM_UI_NODE_IMAGE", "wlm-nodered:latest")
    node["volumes"].extend(
        [
            "./infra/nodered/flows.json:/data/flows.json",
            "./infra/nodered/flows_cred.json:/data/flows_cred.json",
        ]
    )
    (folder / "infra/nodered/flows_cred.json").write_text(
        json.dumps({"wlm-local-mqtt": {"user": "nodered", "password": env["MQTT_PASS_NODERED"]}})
    )
    cfg["services"]["grafana"]["environment"].update(
        GF_ANALYTICS_REPORTING_ENABLED="false",
        GF_ANALYTICS_CHECK_FOR_UPDATES="false",
        GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES="false",
        GF_NEWS_NEWS_FEED_ENABLED="false",
    )
    passwd = "".join(
        user + ":" + env["MQTT_PASS_" + user.upper()] + "\n"
        for user in ["replay", "nodered", "healthcheck"]
    )
    encrypted = subprocess.check_output(
        [
            "docker",
            "run",
            "--network",
            "none",
            "--rm",
            "-i",
            "--entrypoint",
            "sh",
            cfg["services"]["mosquitto"]["image"],
            "-c",
            "umask 077; cat >/tmp/p && mosquitto_passwd -U /tmp/p >/dev/null && cat /tmp/p",
        ],
        input=passwd.encode(),
    )
    (folder / "infra/mosquitto/passwd").write_bytes(encrypted)
    (folder / "stack.yml").write_text(yaml.safe_dump(cfg))
    (folder / "fixture.json").write_text(json.dumps(dict(project=project, env=env)))
    return folder


def seed(folder):
    import pandas as pd
    import psycopg
    from evaluate_crossing_risk_followup import generation_params

    from wlm.data.generator import generate_dataset
    from wlm.features.anomaly import build_anomaly_features
    from wlm.features.forecasting import build_forecasting_features
    from wlm.features.grid import resample_to_grid
    from wlm.models.autonomy import compute_all_autonomy
    from wlm.models.bundle import AnomalyBundle, ForecastBundle
    from wlm.models.rules import diagnose_dataframe
    from wlm.tank import load_tank_config

    env = json.loads((folder / "fixture.json").read_text())["env"]
    with psycopg.connect(
        host="127.0.0.1",
        port=env["POSTGRES_HOST_PORT"],
        dbname="wlm",
        user="postgres",
        password=env["POSTGRES_PASSWORD"],
    ) as db:
        now = pd.Timestamp(db.execute("SELECT now()").fetchone()[0]).floor("15min")
        cfg = generation_params(853100, 11, [7, 2, 2])
        cfg["start_time"] = (now - pd.Timedelta(days=11)).isoformat()
        raw, _ = generate_dataset(cfg, load_tank_config(ROOT / "config/tank.yaml"))
        grid = resample_to_grid(raw)
        models = ROOT / "models" / "serving_cache"
        if not models.is_dir():
            models = ROOT / "models"
        h6 = ForecastBundle.load(models / "wlm-forecast-6h")
        h24 = ForecastBundle.load(models / "wlm-forecast-24h")
        anom = AnomalyBundle.load(models / "wlm-anomaly-iforest")
        f = build_forecasting_features(grid, profile=h6.profile).tail(288)
        a = build_anomaly_features(grid, raw=raw, profile=anom.profile).tail(288)
        scores = anom.detector.score(a)
        flags = anom.detector.predict(a)
        diagnoses = diagnose_dataframe(a, flags)
        p6, p24 = h6.predict(f), h24.predict(f)
        assert db.execute("SELECT count(*) FROM measurements").fetchone()[0] == 0
        with db.cursor().copy("""COPY measurements(time,device_id,seq,distance_cm,level_pct,
            volume_l,pump_on,sensor_ok,rssi,source,schema_version,ingested_at) FROM STDIN""") as cp:
            for r in raw.itertuples():
                cp.write_row(
                    (
                        r.ts,
                        r.device_id,
                        r.seq,
                        r.distance_cm,
                        r.level_pct,
                        r.volume_l,
                        r.pump_on,
                        r.sensor_ok,
                        r.rssi,
                        r.source,
                        1,
                        r.ts,
                    )
                )
        with db.cursor() as cur:
            forecasts, alarms, metrics = [], [], []
            for i, r in enumerate(f.itertuples()):
                for horizon, model, values in [(6, h6, p6), (24, h24, p24)]:
                    forecasts.append(
                        (
                            r.time,
                            "tank-01",
                            horizon,
                            r.time + pd.Timedelta(hours=horizon),
                            float(values[i]),
                            model.model_name,
                            model.version,
                        )
                    )
                alarms.append(
                    (
                        r.time,
                        "tank-01",
                        float(scores[i]),
                        bool(flags[i]),
                        diagnoses.iloc[i],
                        json.dumps(dict(threshold=float(anom.detector.threshold))),
                        anom.version,
                    )
                )
                estimates = compute_all_autonomy(
                    r.level,
                    grid.loc[r.Index, "volume_l"],
                    r.time,
                    r.outflow_lph_1h,
                    p6[i],
                    p24[i],
                    h6.profile,
                )
                for key, value in [
                    ("autonomy_rate_h", estimates.a1_current_rate_hours),
                    ("autonomy_profile_h", estimates.a2_profile_hours),
                    ("autonomy_forecast_eta_h", estimates.a3_forecast_eta_hours),
                ]:
                    if value is not None:
                        metrics.append((r.time, "tank-01", key, float(value)))
            cur.executemany("INSERT INTO forecasts VALUES (%s,%s,%s,%s,%s,%s,%s)", forecasts)
            cur.executemany("INSERT INTO anomaly_scores VALUES (%s,%s,%s,%s,%s,%s,%s)", alarms)
            cur.executemany(
                "INSERT INTO monitoring_metrics(time,device_id,metric,value) VALUES (%s,%s,%s,%s)",
                metrics,
            )
            cur.execute("""INSERT INTO alerts(time,device_id,alert_type,severity,message)
                VALUES (now()-interval '15 minutes','tank-01','TEST','info',
                'Isolated dashboard test. No notification sent.')""")
        print(len(raw), len(forecasts), len(alarms), len(metrics))
