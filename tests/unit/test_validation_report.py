from __future__ import annotations

import csv
import json

from wlm.validation.report import evaluate_criteria, render_report


def _write_json(root, relative_path: str, data: dict) -> None:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_forecast_csv(root, horizon: str) -> None:
    path = root / f"reports/forecast_comparison_{horizon}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["model", "test_mae"])
        writer.writeheader()
        writer.writerows(
            [
                {"model": "persistence", "test_mae": "12.0"},
                {"model": "seasonal_naive", "test_mae": "11.0"},
                {"model": "lgbm_l2", "test_mae": "8.0"},
                {"model": "lgbm_l1", "test_mae": "9.0"},
            ]
        )


def test_report_evaluates_measured_model_and_early_warning_thresholds(tmp_path) -> None:
    _write_forecast_csv(tmp_path, "6h")
    _write_forecast_csv(tmp_path, "24h")
    _write_json(
        tmp_path,
        "reports/early_warning.json",
        {
            "target_lead_time_hours": 6.0,
            "false_alarms_per_week": 0.5,
            "crossings": [{"lead_time_hours": 7.0}, {"lead_time_hours": 10.0}],
        },
    )
    _write_json(
        tmp_path,
        "reports/anomaly_evaluation.json",
        {"test": {"event_recall_by_type": {"leak": 1.0, "sensor_frozen": 1.0}}},
    )
    _write_json(
        tmp_path,
        "reports/evidence/phase9_isolated_replay.json",
        {
            "forecast_counts_per_horizon": {"6h": 2017, "24h": 2017},
            "forecast_gaps_over_15m_per_horizon": {"6h": 0, "24h": 0},
            "forecast_max_gap_minutes_per_horizon": {"6h": 15, "24h": 15},
            "reference_mae_6h_pp": 8.99,
            "retrain_threshold_6h_pp": 13.49,
            "latest_drift_share": 0.75,
            "first_two_degraded_checks_6h_pp": [13.61, 14.45],
            "performance_checks_6h": 20,
            "drift_reports": 18,
            "retrain_events": 28,
            "promoted_candidates": 0,
            "messages_persisted": 30108,
            "messages_sent": 30108,
        },
    )

    results = {criterion.number: criterion for criterion in evaluate_criteria(tmp_path)}

    assert results[4].status == "PASS"
    assert results[5].status == "PASS"
    assert results[6].status == "PARTIAL"
    assert results[3].status == "PARTIAL"
    assert results[9].status == "PARTIAL"
    assert "0 candidates promoted" in results[9].measurement


def test_criterion_7_fails_when_dvc_is_dirty_despite_mlflow_thresholds(tmp_path) -> None:
    _write_json(
        tmp_path,
        "reports/success/07_mlops_versioning.json",
        {
            "mlflow": {
                "forecast_experiment": {
                    "by_horizon": {
                        "6h": {"finished": 43},
                        "24h": {"finished": 85, "running": 40},
                    }
                },
                "registered_models": [
                    {"name": name, "champion_version": "1"}
                    for name in (
                        "wlm-forecast-6h",
                        "wlm-forecast-24h",
                        "wlm-anomaly-iforest",
                    )
                ],
            },
            "dvc": {
                "status_clean": False,
                "status_exit_code": 0,
                "changed_stages": ["train_forecast"],
                "dag_printed": True,
                "dag_exit_code": 0,
            },
        },
    )

    criterion = {item.number: item for item in evaluate_criteria(tmp_path)}[7]

    assert criterion.status == "FAIL"
    assert "DVC status dirty in 1 stages" in criterion.measurement
    assert "40 still marked RUNNING" in criterion.measurement


def test_criterion_7_passes_when_all_tracking_requirements_are_met(tmp_path) -> None:
    _write_json(
        tmp_path,
        "reports/success/07_mlops_versioning.json",
        {
            "mlflow": {
                "forecast_experiment": {
                    "by_horizon": {
                        "6h": {"finished": 6},
                        "24h": {"finished": 6},
                    }
                },
                "registered_models": [
                    {"name": name, "champion_version": "1"}
                    for name in (
                        "wlm-forecast-6h",
                        "wlm-forecast-24h",
                        "wlm-anomaly-iforest",
                    )
                ],
            },
            "dvc": {
                "status_clean": True,
                "status_exit_code": 0,
                "changed_stages": [],
                "dag_printed": True,
                "dag_exit_code": 0,
            },
        },
    )

    criterion = {item.number: item for item in evaluate_criteria(tmp_path)}[7]

    assert criterion.status == "PASS"
    assert "6 (6h), 6 (24h; 0 still marked RUNNING)" in criterion.measurement


def test_report_marks_missing_evidence_and_lists_all_criteria(tmp_path) -> None:
    report = render_report(tmp_path)

    assert "| 1 | **NOT VERIFIED** |" in report
    assert "| 10 | **PARTIAL** |" in report
    assert "0 PASS" in report
    assert report.count("| **") == 10


def test_criterion_4_names_only_available_naive_baselines(tmp_path) -> None:
    for horizon in ("6h", "24h"):
        _write_forecast_csv(tmp_path, horizon)
    path = tmp_path / "reports/forecast_comparison_6h.csv"
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        if row["model"] == "seasonal_naive":
            row["test_mae"] = ""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["model", "test_mae"])
        writer.writeheader()
        writer.writerows(rows)

    criterion = {item.number: item for item in evaluate_criteria(tmp_path)}[4]

    assert criterion.status == "PASS"
    assert "6h: LightGBM 8.00 pp vs persistence 12.00 pp" in criterion.measurement
    assert "lowest finite test MAE among available" in criterion.evidence
