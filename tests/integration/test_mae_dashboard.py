"""Check Grafana eligibility counts on rollback-only test data."""

import json
import os
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest


@pytest.mark.integration
def test_mae_coverage_by_version_and_horizon():
    dashboard = json.loads(
        Path("infra/grafana/dashboards/wlm-mlops.json").read_text(encoding="utf8")
    )
    panel = next(p for p in dashboard["panels"] if p["title"] == "Served forecast model versions")
    device = "test-" + uuid4().hex[:12]
    sql = (
        panel["targets"][0]["rawSql"]
        .replace("${device:sqlstring}", f"'{device}'")
        .replace("$__timeFilter(time)", "time <= now()")
    )
    with (
        psycopg.connect(
            host="127.0.0.1",
            port=int(os.getenv("POSTGRES_HOST_PORT", "5433")),
            dbname=os.environ["POSTGRES_DB"],
            user=os.environ["POSTGRES_USER"],
            password=os.environ["POSTGRES_PASSWORD"],
        ) as db,
        db.transaction(force_rollback=True),
    ):
        db.execute(
            """INSERT INTO measurements(time,device_id,seq,sensor_ok,pump_on,source,
            level_pct,distance_cm,volume_l)
        SELECT now()-i*interval '15 min',%s,i,i<>2,false,'replay',
            CASE WHEN i<>2 THEN 50 END,CASE WHEN i<>2 THEN 90 END,CASE WHEN i<>2 THEN 589 END
        FROM generate_series(0,192) i""",
            (device,),
        )
        db.execute(
            """INSERT INTO forecasts(made_at,device_id,horizon_h,target_time,
            pred_level_pct,model_name,model_version)
        SELECT now()-i*interval '15 min'-h*interval '1 hour',%s,h,now()-i*interval '15 min',
            50,'test',CASE WHEN h=24 AND i>=97 THEN 'old' ELSE 'current' END
        FROM generate_series(-1,192) i CROSS JOIN (VALUES(6),(24)) v(h)""",
            (device,),
        )
        db.execute(
            """INSERT INTO anomaly_scores(time,device_id,score,is_anomaly,diagnosis)
        VALUES(now()-interval '15 minutes',%s,1,true,'sensor_spike')""",
            (device,),
        )
        db.execute("SET LOCAL ROLE wlm_grafana")
        rows = db.execute(sql).fetchall()
        assert [r[:3] for r in rows] == [("6h", "current", 190), ("24h", "current", 95)]
