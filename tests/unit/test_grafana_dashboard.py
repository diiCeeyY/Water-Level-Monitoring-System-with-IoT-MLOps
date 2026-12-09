import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_PATH = ROOT / "infra" / "grafana" / "dashboards" / "wlm-mlops.json"


def test_mlops_dashboard_is_provisionable_and_covers_phase_nine_metrics():
    dashboard = json.loads(DASHBOARD_PATH.read_text(encoding="utf-8"))
    panels = dashboard["panels"]
    titles = {panel["title"] for panel in panels}

    assert dashboard["uid"] == "wlm-mlops"
    assert dashboard["refresh"] == "1m"
    assert titles == {
        "Rolling forecast MAE",
        "Input drift share",
        "Served forecast model versions",
        "Retraining events",
    }
    assert len({panel["id"] for panel in panels}) == len(panels)
    assert all(
        panel["datasource"]["uid"] == "timescaledb"
        and all(target["datasource"]["uid"] == "timescaledb" for target in panel["targets"])
        for panel in panels
    )

    queries = [target["rawSql"] for panel in panels for target in panel["targets"]]
    assert any("mae_6h_rolling" in query and "mae_24h_rolling" in query for query in queries)
    assert any("metric = 'drift_share'" in query for query in queries)
    assert any("FROM forecasts" in query and "model_version" in query for query in queries)
    assert any("FROM retrain_events" in query for query in queries)
