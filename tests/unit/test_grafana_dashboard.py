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


def test_live_dashboard_allows_its_own_refresh_interval():
    import yaml

    main = json.loads((DASHBOARD_PATH.parent / "wlm-main.json").read_text(encoding="utf-8"))
    grafana = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["grafana"]
    assert main["refresh"] == "2s"
    assert main["refresh"] in main["timepicker"]["refresh_intervals"]
    assert grafana["environment"]["GF_DASHBOARDS_MIN_REFRESH_INTERVAL"] == "2s"


def test_latest_pump_reading_wins_even_within_the_same_minute():
    main = json.loads((DASHBOARD_PATH.parent / "wlm-main.json").read_text(encoding="utf-8"))
    panels = {p["title"]: p for p in main["panels"]}
    assert len(panels) == len({p["id"] for p in main["panels"]}) == 11
    timeline = panels["Pump state"]["targets"][0]["rawSql"]
    assert "ORDER BY date_trunc('minute', m.time), m.time DESC" in timeline
    pump = panels["Current pump"]
    assert "ORDER BY time DESC LIMIT 1" in pump["targets"][0]["rawSql"]
    options = pump["fieldConfig"]["defaults"]["mappings"][0]["options"]
    assert [options[k]["text"] for k in ("0", "1")] == ["OFF", "ON"]
    assert panels["Current volume"]["fieldConfig"]["defaults"]["unit"] == "suffix: L"


def test_dashboard_evidence_requires_matching_data_and_screenshots(tmp_path):
    import shutil

    from wlm.validation.report import _criterion_2

    path = Path("reports/success/dashboard")
    folder = tmp_path / path
    shutil.copytree(ROOT / path, folder)
    assert _criterion_2(tmp_path).status == "PASS"
    evidence = folder / "latency.json"
    d = json.loads(evidence.read_text())
    d["samples"][-1]["dashboard_observed_s"] = 5.01
    evidence.write_text(json.dumps(d))
    assert _criterion_2(tmp_path).status == "FAIL"
    d["samples"][-1]["grafana"]["pump_now"][1] = 2
    evidence.write_text(json.dumps(d))
    assert _criterion_2(tmp_path).status == "PARTIAL"
    shutil.copyfile(ROOT / path / "latency.json", evidence)
    (folder / "publish-01.png").unlink()
    assert _criterion_2(tmp_path).status == "PARTIAL"
