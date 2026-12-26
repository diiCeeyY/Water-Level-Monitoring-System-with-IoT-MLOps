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
        "reports/success/05_alert_lead_time_replay.json",
        {
            "evaluation_split": "test",
            "target_lead_time_hours": 6.0,
            "false_alarms_per_week": 0.5,
            "test_crossings": [{"lead_time_hours": 7.0}, {"lead_time_hours": 10.0}],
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
    assert results[3].status == "NOT VERIFIED"
    assert results[9].status == "PARTIAL"
    assert "0 candidates promoted" in results[9].measurement


def test_criterion_5_is_not_verified_without_held_out_crossings(tmp_path) -> None:
    _write_json(
        tmp_path,
        "reports/early_warning.json",
        {
            "target_lead_time_hours": 6.0,
            "false_alarms_per_week": 0.5,
            "crossings": [{"lead_time_hours": 10.0}],
        },
    )
    _write_json(
        tmp_path,
        "reports/success/05_alert_lead_time_replay.json",
        {
            "evaluation_split": "test",
            "target_lead_time_hours": 6.0,
            "false_alarms_per_week": 0.5,
            "test_crossings": [],
        },
    )

    criterion = {item.number: item for item in evaluate_criteria(tmp_path)}[5]

    assert criterion.status == "NOT VERIFIED"
    assert "No critical crossings" in criterion.measurement


def test_criterion_5_prefers_final_sealed_failure_over_old_no_crossing_report(tmp_path) -> None:
    _write_json(
        tmp_path,
        "reports/success/05_alert_lead_time_replay.json",
        {
            "evaluation_split": "test",
            "target_lead_time_hours": 6.0,
            "false_alarms_per_week": None,
            "test_crossings": [],
        },
    )
    _write_json(
        tmp_path,
        "reports/success/sealed_evaluation_replacement_20261210.json",
        {
            "production_alert_replay": {
                "status": "FAIL",
                "critical_crossings": [
                    {"lead_time_hours": 14.1, "meets_6h_target": True},
                    {"lead_time_hours": 0.0, "meets_6h_target": False},
                ],
                "false_alarms_per_week": 0.47,
            }
        },
    )

    criterion = {item.number: item for item in evaluate_criteria(tmp_path)}[5]

    assert criterion.status == "FAIL"
    assert "2 critical crossings; 1/2 met the 6 h target" in criterion.measurement
    assert "0.47 false alarms/week" in criterion.measurement


def _criterion_3_evidence() -> dict:
    return {
        "schema_version": 1,
        "device_id": "tank-criterion3",
        "test_period_start_utc": "2026-09-23T00:00:00Z",
        "test_period_end_utc": "2026-09-26T00:00:00Z",
        "expected_test_window_measurements": 4308,
        "persisted_test_window_measurements": 4308,
        "forecast_counts_per_horizon": {"6h": 288, "24h": 288},
        "forecast_gaps_over_15m_per_horizon": {"6h": 0, "24h": 0},
        "forecast_max_gap_minutes_per_horizon": {"6h": 15, "24h": 15},
        "paired_timestamps": 288,
        "unpaired_timestamps_per_horizon": {"6h": 0, "24h": 0},
    }


def test_criterion_3_passes_for_complete_three_day_paired_coverage(tmp_path) -> None:
    _write_json(
        tmp_path,
        "reports/success/03_forecast_coverage.json",
        _criterion_3_evidence(),
    )

    criterion = {item.number: item for item in evaluate_criteria(tmp_path)}[3]

    assert criterion.status == "PASS"
    assert "288 paired timestamps" in criterion.measurement


def test_criterion_3_fails_when_horizon_timestamps_are_unpaired(tmp_path) -> None:
    evidence = _criterion_3_evidence()
    evidence["unpaired_timestamps_per_horizon"]["24h"] = 1
    _write_json(tmp_path, "reports/success/03_forecast_coverage.json", evidence)

    criterion = {item.number: item for item in evaluate_criteria(tmp_path)}[3]

    assert criterion.status == "FAIL"
    assert "24h has 1 unpaired forecast timestamps" in criterion.measurement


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


def test_criterion_4_surfaces_failed_24h_bias_gate_alongside_mae_pass(tmp_path) -> None:
    for horizon in ("6h", "24h"):
        _write_forecast_csv(tmp_path, horizon)
    _write_json(
        tmp_path,
        "reports/success/24h_bias_revalidation.json",
        {
            "selected_model": "lgbm_l2",
            "selected_model_test_metrics": {"bias_pp": -5.7065},
            "gate_passed": False,
        },
    )

    criterion = {item.number: item for item in evaluate_criteria(tmp_path)}[4]

    assert criterion.status == "PASS"
    assert "24h lgbm_l2 test bias -5.71 pp" in criterion.measurement
    assert "promotion gate FAIL" in criterion.measurement


def test_criterion_4_uses_final_sealed_mae_instead_of_development_test_csvs(tmp_path) -> None:
    for horizon in ("6h", "24h"):
        _write_forecast_csv(tmp_path, horizon)
    _write_json(
        tmp_path,
        "reports/success/sealed_evaluation_replacement_20261210.json",
        {
            "forecast": {
                "6h": {
                    "model_mae_pp": 10.30,
                    "best_baseline": "persistence",
                    "best_baseline_mae_pp": 14.38,
                    "normal_bias_pp": -4.23,
                    "normal_bias_limit_pp": 2.0,
                    "normal_bias_passed": False,
                },
                "24h": {
                    "model_mae_pp": 19.71,
                    "best_baseline": "persistence",
                    "best_baseline_mae_pp": 27.81,
                    "normal_bias_pp": -5.90,
                    "normal_bias_limit_pp": 3.0,
                    "normal_bias_passed": False,
                },
            }
        },
    )

    criterion = {item.number: item for item in evaluate_criteria(tmp_path)}[4]

    assert criterion.status == "PASS"
    assert "6h: LightGBM 10.30 pp vs persistence 14.38 pp" in criterion.measurement
    assert "24h: LightGBM 19.71 pp vs persistence 27.81 pp" in criterion.measurement
    assert "normal bias -5.90 pp (±3 pp gate FAIL)" in criterion.measurement


def test_communications_require_original_strict_latency_limit(tmp_path):
    for median, count, expected in (
        (1.999, 342, "PASS"),
        (2.0, 360, "FAIL"),
        (2.385, 360, "FAIL"),
        (0.5, 341, "FAIL"),
        (-0.1, 360, "FAIL"),
    ):
        _write_json(
            tmp_path,
            "reports/success/01_comms.json",
            {
                "window": {"duration_seconds": 1800},
                "received_unique_sequence_numbers": count,
                "expected_messages": 360,
                "latency_seconds": {"median": median},
                "sequence": {"continuous": True},
            },
        )
        assert evaluate_criteria(tmp_path)[0].status == expected


def test_anomaly_success_requires_deadlines_diagnosis_and_false_alarm_budget(tmp_path):
    delays = dict(
        sensor_blocked=[60],
        sensor_spike=[5],
        sensor_dropout=[15],
        sensor_frozen=[40],
        slow=[360],
        burst=[45],
    )
    evidence = dict(
        event_recall_by_type=dict(leak=1, sensor_frozen=1, sensor_blocked=1),
        diagnosis_accuracy=0.8,
        false_alarms_per_week=1,
        first_detection_minutes=delays,
    )
    for changes, expected in (
        ({}, "PASS"),
        ({"diagnosis_accuracy": 0.79}, "FAIL"),
        ({"false_alarms_per_week": 1.001}, "FAIL"),
        ({"first_detection_minutes": None}, "PARTIAL"),
        ({"first_detection_minutes": dict(delays, slow=[361])}, "FAIL"),
        ({"first_detection_minutes": dict(delays, sensor_frozen=[None])}, "FAIL"),
    ):
        _write_json(tmp_path, "reports/anomaly_evaluation.json", {"test": evidence | changes})
        assert evaluate_criteria(tmp_path)[5].status == expected


def test_retraining_requires_both_served_versions_and_measured_recovery(tmp_path):
    folder = "reports/development"
    promoted_at = "2026-10-17T00:00:00+00:00"
    _write_json(
        tmp_path,
        f"{folder}/sustained_shift_gates.json",
        {
            "checks": [
                {
                    "time": promoted_at,
                    "reason": "performance_degradation_triggered",
                    "decisions": [
                        {
                            "horizon": f"{h}h",
                            "gate_passed": True,
                            "promoted": True,
                            "challenger_version": "12",
                        }
                        for h in (6, 24)
                    ],
                }
            ]
        },
    )
    _write_json(
        tmp_path,
        f"{folder}/post_promotion.json",
        {
            "promoted_at": promoted_at,
            "forecasts_from_api": {
                "forecasts": [{"horizon_h": h, "version": "12"} for h in (6, 24)]
            },
            "by_horizon": {f"{h}h": {"original_reference_pp": 10.0} for h in (6, 24)},
        },
    )
    for short_samples, error, version, expected in (
        (96, 12.0, "12", "PASS"),
        (96, 12.01, "12", "NOT VERIFIED"),
        (95, 11.0, "12", "NOT VERIFIED"),
        (96, 11.0, "11", "NOT VERIFIED"),
    ):
        _write_json(
            tmp_path,
            f"{folder}/post_promotion_worker.json",
            {
                "drift_share": 0.75,
                "last_evaluation_at": "2026-10-27T00:00:00+00:00",
                "persisted_metrics": [
                    {
                        "horizon_h": 6,
                        "sample_count": short_samples,
                        "model_version": version,
                        "mae": error,
                    },
                    {"horizon_h": 24, "sample_count": 192, "model_version": "12", "mae": 10.0},
                ],
            },
        )
        assert evaluate_criteria(tmp_path)[8].status == expected


def test_receipt_evidence_only_confirms_distinct_message_types(tmp_path):
    required = [
        "LEVEL_CRITICAL",
        "LEVEL_LOW_PREDICTED",
        "ANOMALY_LEAK",
        "SENSOR_FROZEN",
        "PUMP_NO_FLOW",
    ]
    _write_json(
        tmp_path,
        "reports/development/alert_path.json",
        {"checks": [{"expected": kind, "passed": True} for kind in required]},
    )
    path = "reports/development/telegram_receipts.json"
    evidence = {"test_id": "demo", "evidence": "screenshots"}
    for subset in (required[:2], [None], "LEVEL_CRITICAL"):
        _write_json(tmp_path, path, dict(evidence, confirmed_types=subset))
        assert "pending" in evaluate_criteria(tmp_path)[9].measurement
    _write_json(tmp_path, path, dict(evidence, confirmed_types=required + required))
    item = evaluate_criteria(tmp_path)[9]
    assert item.status == "PARTIAL"
    assert "5 distinct types" in item.measurement
