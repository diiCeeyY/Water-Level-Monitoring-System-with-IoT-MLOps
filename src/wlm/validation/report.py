"""Generate a fact-based summary of the project's ten success criteria."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
REPORT_PATH = Path("reports/success_criteria.md")
SEALED_EVALUATION_PATH = "reports/success/sealed_evaluation_replacement_20261210.json"
VALID_STATUSES = {"PASS", "PARTIAL", "FAIL", "NOT VERIFIED"}


@dataclass(frozen=True)
class Criterion:
    number: int
    status: str
    measurement: str
    evidence: str

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Unknown success-criterion status: {self.status}")


def _read_json(root: Path, relative_path: str) -> dict[str, Any] | None:
    path = root / relative_path
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read validation evidence {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Validation evidence must be a JSON object: {path}")
    return value


def _read_csv(root: Path, relative_path: str) -> list[dict[str, str]] | None:
    path = root / relative_path
    if not path.is_file():
        return None
    try:
        with path.open(newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))
    except OSError as exc:
        raise ValueError(f"Could not read validation evidence {path}: {exc}") from exc


def _finite_number(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


COMMS_MEDIAN_LIMIT_S = 2.0


def _criterion_1(root: Path) -> Criterion:
    paths = (
        "reports/success/01_comms.json",
        "reports/success/01_comms_synced_20261212.json",
        "reports/development/wokwi_baseline.json",
        "reports/development/wokwi_30min.json",
    )
    runs = []
    for path in paths:
        report = _read_json(root, path)
        if report is None:
            continue
        count = _finite_number(report["received_unique_sequence_numbers"])
        median = _finite_number(report["latency_seconds"]["median"])
        if report["window"]["duration_seconds"] != 1800 or report["expected_messages"] != 360:
            raise ValueError(f"Unexpected communications window in {path}")
        if count is None or median is None:
            return Criterion(
                1, "FAIL", "The 30-minute run has no usable latency measurement.", path
            )
        passed = (
            342 <= count <= 360
            and 0 <= median < COMMS_MEDIAN_LIMIT_S
            and report["sequence"]["continuous"]
        )
        runs.append((path, count, median, passed))
    if not runs:
        return Criterion(
            1,
            "NOT VERIFIED",
            "No machine-readable 30-minute Wokwi communications run is recorded.",
            "Capture expected/received message counts, sequence continuity, and median "
            "ingestion latency in reports/success/01_comms.json.",
        )
    _, count, median, passed = runs[-1]
    measurement = (
        f"Latest 30-minute run received {count:.0f}/360 readings "
        f"with median latency {median:.3f} s. "
        f"Required ≥95% delivery, continuous sequence and median <{COMMS_MEDIAN_LIMIT_S:g} s."
    )
    if len(runs) > 1:
        _, earlier_count, earlier_median, _ = runs[-2]
        measurement += (
            f" Earlier run received {earlier_count:.0f}/360, median {earlier_median:.3f} s."
        )
    evidence = ", ".join(run[0] for run in runs)
    return Criterion(1, "PASS" if passed else "FAIL", measurement, evidence)


def _check_full_stack_dashboard(root: Path) -> Criterion:
    path = "reports/development/dashboard.json"
    data = _read_json(root, path) or {}
    timings = data.get("first_visible_seconds", {})
    rows = data.get("rows", {})
    expected = {
        "Current level",
        "Current volume",
        "Last message age",
        "Messages / minute",
        "Level history",
        "Pump state",
        "Alerts",
        "Forecast overlay",
        "Autonomy",
        "Anomaly score",
        "Current pump",
    }
    latency = _finite_number(data.get("screenshot_seconds"))
    inserted = _finite_number(data.get("database_seconds"))
    screenshot = root / "reports/development/dashboard.png"
    if (
        not isinstance(timings, dict)
        or set(timings) != expected
        or latency is None
        or inserted is None
        or not screenshot.is_file()
        or screenshot.stat().st_size == 0
        or not isinstance(rows, dict)
        or not all(
            (_finite_number(rows.get(k)) or 0) >= n
            for k, n in {
                "measurements": 15,
                "horizons": 2,
                "anomaly": 1,
                "autonomy": 2,
                "critical": 1,
            }.items()
        )
    ):
        return Criterion(
            2,
            "PARTIAL",
            "Insufficient evidence of a complete dashboard refresh.",
            "Run scripts.check_dashboard against the isolated stack.",
        )
    passed = (
        data.get("passed") is True
        and 0 <= inserted <= latency <= 5
        and all(
            (v := _finite_number(t)) is not None and 0 <= v <= latency for t in timings.values()
        )
    )
    return Criterion(
        2,
        "PASS" if passed else "FAIL",
        f"Local MQTT replay reached SQL in {inserted:.3f} s "
        f"and all eleven panels in {latency:.3f} s including screenshot.",
        f"{path} and reports/development/dashboard.png",
    )


def _criterion_4(root: Path) -> Criterion:
    sealed = _read_json(root, SEALED_EVALUATION_PATH)
    if sealed is not None:
        forecasts = sealed.get("forecast")
        if not isinstance(forecasts, dict):
            return Criterion(
                4,
                "NOT VERIFIED",
                "Final sealed forecast metrics are missing.",
                f"Malformed evidence: {SEALED_EVALUATION_PATH}.",
            )
        results: list[str] = []
        passed = True
        for horizon in ("6h", "24h"):
            metrics = forecasts.get(horizon)
            if not isinstance(metrics, dict):
                return Criterion(
                    4,
                    "NOT VERIFIED",
                    f"Final sealed {horizon} metrics are missing.",
                    f"Malformed evidence: {SEALED_EVALUATION_PATH}.",
                )
            model_mae = _finite_number(metrics.get("model_mae_pp"))
            baseline_mae = _finite_number(metrics.get("best_baseline_mae_pp"))
            baseline_name = metrics.get("best_baseline")
            bias = _finite_number(metrics.get("normal_bias_pp"))
            bias_limit = _finite_number(metrics.get("normal_bias_limit_pp"))
            if (
                model_mae is None
                or baseline_mae is None
                or not isinstance(baseline_name, str)
                or bias is None
                or bias_limit is None
            ):
                return Criterion(
                    4,
                    "NOT VERIFIED",
                    f"Final sealed {horizon} metrics are incomplete.",
                    f"Malformed evidence: {SEALED_EVALUATION_PATH}.",
                )
            horizon_passed = model_mae < baseline_mae
            passed = passed and horizon_passed
            results.append(
                f"{horizon}: LightGBM {model_mae:.2f} pp vs {baseline_name} "
                f"{baseline_mae:.2f} pp; normal bias {bias:.2f} pp "
                f"(±{bias_limit:.0f} pp gate "
                f"{'PASS' if metrics.get('normal_bias_passed') is True else 'FAIL'})"
            )
        return Criterion(
            4,
            "PASS" if passed else "FAIL",
            "; ".join(results) + ".",
            f"Final once-only sealed evaluation: {SEALED_EVALUATION_PATH}. "
            "MAE status is separate from the additional normal-regime bias gate.",
        )

    results: list[str] = []
    passed = True
    for horizon in ("6h", "24h"):
        rows = _read_csv(root, f"reports/forecast_comparison_{horizon}.csv")
        if not rows:
            return Criterion(
                4,
                "NOT VERIFIED",
                "Forecast comparison evidence is missing or empty.",
                f"Expected reports/forecast_comparison_{horizon}.csv.",
            )
        by_model = {row.get("model", ""): row for row in rows}
        naive = [
            (name, value)
            for name in ("persistence", "seasonal_naive")
            if (value := _finite_number(by_model.get(name, {}).get("test_mae"))) is not None
        ]
        lightgbm = [
            value
            for name in ("lgbm_l2", "lgbm_l1")
            if (value := _finite_number(by_model.get(name, {}).get("test_mae"))) is not None
        ]
        if not naive or not lightgbm:
            return Criterion(
                4,
                "NOT VERIFIED",
                f"{horizon} comparison lacks a finite naive or LightGBM test MAE.",
                f"See reports/forecast_comparison_{horizon}.csv.",
            )
        best_naive_name, best_naive = min(naive, key=lambda item: item[1])
        best_lightgbm = min(lightgbm)
        passed = passed and best_lightgbm < best_naive
        results.append(
            f"{horizon}: LightGBM {best_lightgbm:.2f} pp vs {best_naive_name} {best_naive:.2f} pp"
        )
    bias_evidence = _read_json(root, "reports/success/24h_bias_revalidation.json")
    if bias_evidence is not None:
        selected_model = bias_evidence.get("selected_model")
        selected_metrics = bias_evidence.get("selected_model_test_metrics")
        test_bias = (
            _finite_number(selected_metrics.get("bias_pp"))
            if isinstance(selected_metrics, dict)
            else None
        )
        if (
            isinstance(selected_model, str)
            and test_bias is not None
            and bias_evidence.get("gate_passed") is False
        ):
            results.append(
                f"24h {selected_model} test bias {test_bias:.2f} pp; ±2 pp promotion gate FAIL"
            )
    return Criterion(
        4,
        "PASS" if passed else "FAIL",
        "; ".join(results) + ".",
        "Test-period MAE from reports/forecast_comparison_6h.csv and "
        "reports/forecast_comparison_24h.csv; compares LightGBM against the lowest "
        "finite test MAE among available persistence and seasonal-naive baselines. "
        "A passing MAE comparison does not imply the separate 24 h bias promotion gate passes.",
    )


def _criterion_5(root: Path) -> Criterion:
    sealed = _read_json(root, SEALED_EVALUATION_PATH)
    if sealed is not None:
        replay = sealed.get("production_alert_replay")
        crossings = replay.get("critical_crossings") if isinstance(replay, dict) else None
        if not isinstance(crossings, list):
            return Criterion(
                5,
                "NOT VERIFIED",
                "Final sealed critical-crossing evidence is missing.",
                f"Malformed evidence: {SEALED_EVALUATION_PATH}.",
            )
        if not crossings:
            return Criterion(
                5,
                "NOT VERIFIED",
                "No critical crossings occurred in the sealed period, so lead time "
                "cannot be measured.",
                f"Evidence: {SEALED_EVALUATION_PATH}.",
            )
        lead_rows = [
            (
                _finite_number(row.get("lead_time_hours")),
                row.get("meets_6h_target"),
            )
            for row in crossings
            if isinstance(row, dict)
        ]
        if len(lead_rows) != len(crossings) or any(
            lead is None or not isinstance(meets_target, bool) for lead, meets_target in lead_rows
        ):
            return Criterion(
                5,
                "NOT VERIFIED",
                "Final sealed crossing lead-time data is incomplete.",
                f"Malformed evidence: {SEALED_EVALUATION_PATH}.",
            )
        met_count = sum(meets_target and lead >= 6 for lead, meets_target in lead_rows)
        minimum_lead = min(lead for lead, _ in lead_rows if lead is not None)
        false_alarms = _finite_number(replay.get("false_alarms_per_week"))
        false_alarm_text = (
            f"{false_alarms:.2f} false alarms/week"
            if false_alarms is not None
            else "false-alarm rate not reported"
        )
        passed = met_count == len(crossings) and false_alarms is not None and 0 <= false_alarms <= 1
        return Criterion(
            5,
            "PASS" if passed else "FAIL",
            f"{len(crossings)} critical crossings; {met_count}/{len(crossings)} "
            f"met the 6 h target; minimum lead {minimum_lead:.2f} h; {false_alarm_text}.",
            f"Final once-only production-rule replay: {SEALED_EVALUATION_PATH}. "
            "The project scorecard also requires at most one false alarm per week.",
        )

    evidence_path = "reports/success/05_alert_lead_time_replay.json"
    evidence = _read_json(root, evidence_path)
    if evidence is None:
        return Criterion(
            5,
            "NOT VERIFIED",
            "Champion-model alert replay evidence is missing.",
            f"Expected {evidence_path}.",
        )
    if evidence.get("evaluation_split") != "test":
        return Criterion(
            5,
            "NOT VERIFIED",
            "Early-warning replay is not identified as a held-out test evaluation.",
            f"Evidence: {evidence_path}.",
        )
    crossings = evidence.get("test_crossings")
    if isinstance(crossings, list) and not crossings:
        return Criterion(
            5,
            "NOT VERIFIED",
            "No critical crossings occurred in the held-out test period, so lead time "
            "cannot be measured.",
            f"Evidence: {evidence_path}.",
        )
    target = _finite_number(evidence.get("target_lead_time_hours"))
    false_alarms = _finite_number(evidence.get("false_alarms_per_week"))
    if not isinstance(crossings, list) or not crossings or target is None or false_alarms is None:
        return Criterion(
            5,
            "NOT VERIFIED",
            "Early-warning evidence is incomplete.",
            f"Evidence: {evidence_path}.",
        )
    lead_times = [
        _finite_number(row.get("lead_time_hours")) for row in crossings if isinstance(row, dict)
    ]
    if len(lead_times) != len(crossings) or any(value is None for value in lead_times):
        return Criterion(
            5, "NOT VERIFIED", "Crossing lead-time data is incomplete.", "Malformed report."
        )
    minimum_lead = min(value for value in lead_times if value is not None)
    passed = minimum_lead >= max(6.0, target) and 0 <= false_alarms <= 1.0
    return Criterion(
        5,
        "PASS" if passed else "FAIL",
        f"{len(crossings)} critical crossings; minimum lead {minimum_lead:.2f} h "
        f"(target {target:.1f} h); {false_alarms:.2f} false alarms/week.",
        f"Champion-model alert replay evidence: {evidence_path}.",
    )


def _criterion_6(root: Path) -> Criterion:
    evidence = _read_json(root, "reports/anomaly_evaluation.json")
    if evidence is None:
        return Criterion(
            6,
            "NOT VERIFIED",
            "Anomaly evaluation report is missing.",
            "Expected reports/anomaly_evaluation.json.",
        )
    test = evidence.get("test")
    recalls = test.get("event_recall_by_type") if isinstance(test, dict) else None
    if not isinstance(recalls, dict):
        return Criterion(
            6, "NOT VERIFIED", "Test event-recall data is incomplete.", "Malformed report."
        )
    leak_recall = _finite_number(recalls.get("leak"))
    frozen_recall = _finite_number(recalls.get("sensor_frozen"))
    blocked_recall = _finite_number(recalls.get("sensor_blocked"))
    if leak_recall is None or frozen_recall is None:
        return Criterion(
            6, "NOT VERIFIED", "Leak/frozen-sensor recall is missing.", "Malformed report."
        )
    observed_pass = leak_recall >= 0.9 and frozen_recall >= 0.95
    if blocked_recall is None:
        status = "PARTIAL" if observed_pass else "FAIL"
        blocked_detail = "blocked-sensor test events are absent"
    else:
        passed = observed_pass and blocked_recall >= 0.95
        status = "PASS" if passed else "FAIL"
        blocked_detail = f"blocked recall {blocked_recall:.0%}"
    alarms = _finite_number(test.get("false_alarms_per_week"))
    accuracy = _finite_number(test.get("diagnosis_accuracy"))
    delays = test.get("first_detection_minutes")
    deadlines = dict(
        sensor_blocked=60, sensor_frozen=60, sensor_spike=60, sensor_dropout=60, burst=60, slow=360
    )
    missing = alarms is None or accuracy is None
    late = []
    for kind, limit in deadlines.items():
        values = delays.get(kind) if isinstance(delays, dict) else None
        if not isinstance(values, list) or not values:
            missing = True
            continue
        if any((v := _finite_number(x)) is None or not 0 <= v <= limit for x in values):
            late.append(kind)
    if (
        late
        or (alarms is not None and not 0 <= alarms <= 1)
        or (accuracy is not None and not 0.8 <= accuracy <= 1)
    ):
        status = "FAIL"
    elif missing and status == "PASS":
        status = "PARTIAL"
    detail = (
        "Incomplete timing or quality evidence."
        if missing
        else (
            f"{alarms:.2f} false alarms/week, {accuracy:.0%} diagnosis accuracy. "
            + (
                f"Late or missed events for {', '.join(late)}."
                if late
                else "All required detection deadlines met."
            )
        )
    )
    return Criterion(
        6,
        status,
        f"Test event recall of {leak_recall:.0%} for leaks and {frozen_recall:.0%} "
        f"for frozen sensors, {blocked_detail}. {detail}",
        "Canonical test in reports/anomaly_evaluation.json. Additional development checks "
        "in reports/development/anomaly_seeds.json.",
    )


def _criterion_7(root: Path) -> Criterion:
    path = "reports/development/versioning.json"
    evidence = _read_json(root, path)
    if evidence is None:
        path = "reports/success/07_mlops_versioning.json"
        evidence = _read_json(root, path)
    if evidence is None:
        return Criterion(
            7,
            "NOT VERIFIED",
            "No MLflow and DVC evidence bundle is available.",
            "Capture per-horizon MLflow run counts, champion aliases, `dvc status`, "
            "and `dvc dag` in reports/success/07_mlops_versioning.json.",
        )
    mlflow = evidence.get("mlflow")
    dvc = evidence.get("dvc")
    forecast = mlflow.get("forecast_experiment") if isinstance(mlflow, dict) else None
    horizons = forecast.get("by_horizon") if isinstance(forecast, dict) else None
    models = mlflow.get("registered_models") if isinstance(mlflow, dict) else None
    if (
        not isinstance(horizons, dict)
        or not isinstance(models, list)
        or not isinstance(dvc, dict)
        or not isinstance(dvc.get("status_clean"), bool)
        or not isinstance(dvc.get("dag_printed"), bool)
    ):
        return Criterion(
            7, "NOT VERIFIED", "MLflow or DVC evidence is incomplete.", "Malformed evidence."
        )
    finished_counts = {
        horizon: _finite_number(
            horizons.get(horizon, {}).get("finished")
            if isinstance(horizons.get(horizon), dict)
            else None
        )
        for horizon in ("6h", "24h")
    }
    running_counts = {
        horizon: _finite_number(
            horizons.get(horizon, {}).get("running", 0)
            if isinstance(horizons.get(horizon), dict)
            else 0
        )
        for horizon in ("6h", "24h")
    }
    if any(count is None for count in finished_counts.values()):
        return Criterion(
            7, "NOT VERIFIED", "Finished MLflow run counts are incomplete.", "Malformed evidence."
        )
    if any(count is None for count in running_counts.values()):
        return Criterion(
            7, "NOT VERIFIED", "Running MLflow run counts are malformed.", "Malformed evidence."
        )
    champions = {
        model.get("name"): model.get("champion_version")
        for model in models
        if isinstance(model, dict)
    }
    required_models = {
        "wlm-forecast-6h",
        "wlm-forecast-24h",
        "wlm-anomaly-iforest",
    }
    if not required_models.issubset(champions):
        return Criterion(
            7,
            "NOT VERIFIED",
            "Registered-model alias evidence is incomplete.",
            "Malformed evidence.",
        )
    champion_count = sum(bool(champions[name]) for name in required_models)
    dag_succeeded = dvc.get("dag_printed") and dvc.get("dag_exit_code") == 0
    dvc_status_clean = dvc.get("status_clean") and dvc.get("status_exit_code") == 0
    runs_pass = all(count >= 6 for count in finished_counts.values())
    passed = runs_pass and champion_count == 3 and dvc_status_clean and dag_succeeded
    status = "PASS" if passed else "FAIL"
    changed_stages = dvc.get("changed_stages")
    if not isinstance(changed_stages, list):
        changed_stages = []
    dvc_result = "clean" if dvc_status_clean else f"dirty in {len(changed_stages)} stages"
    unmet_requirements = []
    if not runs_pass:
        unmet_requirements.append("Fewer than six finished forecast runs for a horizon")
    if champion_count != 3:
        unmet_requirements.append("One or more required champion aliases are absent")
    if not dvc_status_clean:
        unmet_requirements.append("The clean-DVC requirement is unmet")
    if not dag_succeeded:
        unmet_requirements.append("The DVC DAG was not successfully printed")
    evidence_summary = (
        "All run-count, alias, and DVC requirements are met."
        if passed
        else "; ".join(unmet_requirements) + "."
    )
    measurement = (
        f"Finished forecast runs: {finished_counts['6h']:.0f} (6h), "
        f"{finished_counts['24h']:.0f} (24h; "
        f"{running_counts['24h']:.0f} still marked RUNNING); "
        f"{champion_count}/3 required champion aliases present; DVC status {dvc_result}; `dvc dag` "
        f"{'printed' if dag_succeeded else 'not verified'}."
    )
    return Criterion(
        7,
        status,
        measurement,
        f"Captured from the MLflow tracking/registry API and DVC CLI in {path}. {evidence_summary}",
    )


def _criterion_8(root: Path) -> Criterion:
    path = "reports/development/clean_checkout.json"
    evidence = _read_json(root, path)
    if evidence is None:
        path = "reports/success/08_clean_start.json"
        evidence = _read_json(root, path)
    if evidence is None:
        return Criterion(
            8,
            "NOT VERIFIED",
            "No isolated clean-start timing and API-response evidence is available.",
            "Run the fresh-clone test and save build/start time, `/ready`, and a valid "
            "`/v1/forecast` response in reports/success/08_clean_start.json.",
        )
    elapsed = _finite_number(evidence.get("elapsed_seconds"))
    limit = _finite_number(evidence.get("time_limit_seconds"))
    compose_exit = _finite_number(evidence.get("compose_exit_code"))
    liveness_status = _finite_number(evidence.get("liveness_http_status"))
    ready_status = _finite_number(evidence.get("ready_http_status"))
    forecast_status = _finite_number(evidence.get("forecast_http_status"))
    model_count = _finite_number(evidence.get("registered_model_count"))
    fresh_clone = evidence.get("fresh_git_clone")
    image_build_succeeded = evidence.get("image_build_succeeded")
    forecast_valid = evidence.get("forecast_valid")
    if (
        None
        in (
            elapsed,
            limit,
            compose_exit,
            liveness_status,
            ready_status,
            forecast_status,
            model_count,
        )
        or not isinstance(fresh_clone, bool)
        or not isinstance(image_build_succeeded, bool)
        or not isinstance(forecast_valid, bool)
    ):
        return Criterion(
            8, "NOT VERIFIED", "Clean-start evidence is incomplete.", "Malformed evidence."
        )
    passed = (
        fresh_clone
        and image_build_succeeded
        and 0 <= elapsed <= min(limit, 600)
        and compose_exit == 0
        and liveness_status == 200
        and ready_status == 200
        and forecast_status == 200
        and forecast_valid
    )
    source_kind = (
        "fresh Git clone" if fresh_clone else "isolated working-tree copy (not a fresh Git clone)"
    )
    failure_reason = evidence.get(
        "failure_reason", "The readiness and forecast requirements were not met."
    )
    if not isinstance(failure_reason, str):
        failure_reason = "The readiness and forecast requirements were not met."
    return Criterion(
        8,
        "PASS" if passed else "FAIL",
        f"Build/start ended after {elapsed:.1f}s (limit {limit:.0f}s); "
        f"Compose exit {compose_exit:.0f}; `/health` {liveness_status:.0f}; "
        f"`/ready` {ready_status:.0f}; `/v1/forecast` {forecast_status:.0f} "
        f"({'valid' if forecast_valid else 'not valid'}); "
        f"{model_count:.0f} registered models; source: {source_kind}.",
        (
            f"Fresh-clone build, readiness, and valid forecast measured in {path}."
            if passed
            else f"Measured in an isolated source snapshot. {failure_reason.rstrip('.')}."
            " The required clean-start criterion is unmet."
        ),
    )


def _criterion_3(root: Path) -> Criterion:
    evidence = _read_json(root, "reports/success/03_forecast_coverage.json")
    if evidence is None:
        return Criterion(
            3,
            "NOT VERIFIED",
            "No structured three-day forecast-coverage report is available.",
            "Capture the test-window measurements, per-horizon forecast counts, paired "
            "timestamps, 15-minute cadence, and gaps in "
            "reports/success/03_forecast_coverage.json.",
        )
    if evidence.get("schema_version") != 1:
        return Criterion(
            3,
            "NOT VERIFIED",
            "Forecast-coverage evidence has an unsupported schema.",
            "Malformed report.",
        )
    if not isinstance(evidence.get("device_id"), str) or not evidence["device_id"].strip():
        return Criterion(
            3, "NOT VERIFIED", "Forecast-coverage test device is missing.", "Malformed report."
        )

    start_value = evidence.get("test_period_start_utc")
    end_value = evidence.get("test_period_end_utc")
    try:
        start = datetime.fromisoformat(start_value.replace("Z", "+00:00"))
        end = datetime.fromisoformat(end_value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError):
        return Criterion(
            3,
            "NOT VERIFIED",
            "Forecast-coverage test period is missing or invalid.",
            "Malformed report.",
        )
    if start.tzinfo is None or end.tzinfo is None:
        return Criterion(
            3,
            "NOT VERIFIED",
            "Forecast-coverage timestamps must include a timezone.",
            "Malformed report.",
        )
    start = start.astimezone(timezone.utc)
    end = end.astimezone(timezone.utc)
    duration_seconds = (end - start).total_seconds()
    if (
        duration_seconds <= 0
        or duration_seconds % (15 * 60) != 0
        or any(
            value.minute % 15 != 0 or value.second != 0 or value.microsecond != 0
            for value in (start, end)
        )
    ):
        return Criterion(
            3,
            "NOT VERIFIED",
            "Forecast-coverage period is invalid for 15-minute cadence.",
            "Malformed report.",
        )
    device_id = evidence["device_id"]

    counts = evidence.get("forecast_counts_per_horizon")
    gaps = evidence.get("forecast_gaps_over_15m_per_horizon")
    max_gaps = evidence.get("forecast_max_gap_minutes_per_horizon")
    unpaired = evidence.get("unpaired_timestamps_per_horizon")
    if not all(isinstance(value, dict) for value in (counts, gaps, max_gaps, unpaired)):
        return Criterion(
            3, "NOT VERIFIED", "Forecast-coverage evidence is incomplete.", "Malformed report."
        )

    horizons = ("6h", "24h")

    def integer_value(value: object) -> int | None:
        number = _finite_number(value)
        if number is None or number < 0 or not number.is_integer():
            return None
        return int(number)

    count_values = {horizon: integer_value(counts.get(horizon)) for horizon in horizons}
    gap_values = {horizon: integer_value(gaps.get(horizon)) for horizon in horizons}
    max_gap_values = {horizon: _finite_number(max_gaps.get(horizon)) for horizon in horizons}
    unpaired_values = {horizon: integer_value(unpaired.get(horizon)) for horizon in horizons}
    paired_timestamps = integer_value(evidence.get("paired_timestamps"))
    expected_measurements = integer_value(evidence.get("expected_test_window_measurements"))
    persisted_measurements = integer_value(evidence.get("persisted_test_window_measurements"))
    if (
        any(value is None for value in count_values.values())
        or any(value is None for value in gap_values.values())
        or any(value is None or value < 0 for value in max_gap_values.values())
        or any(value is None for value in unpaired_values.values())
        or paired_timestamps is None
        or expected_measurements is None
        or persisted_measurements is None
    ):
        return Criterion(
            3, "NOT VERIFIED", "Forecast-coverage measurements are incomplete.", "Malformed report."
        )

    expected_forecasts = int(duration_seconds / (15 * 60))
    failures: list[str] = []
    if duration_seconds != 3 * 24 * 60 * 60:
        failures.append("test window is not exactly three days")
    if expected_measurements <= 0 or persisted_measurements != expected_measurements:
        failures.append(
            f"{persisted_measurements}/{expected_measurements} test-window measurements persisted"
        )
    for horizon in horizons:
        if count_values[horizon] != expected_forecasts:
            failures.append(f"{horizon} has {count_values[horizon]}/{expected_forecasts} forecasts")
        if gap_values[horizon] != 0 or max_gap_values[horizon] > 15:
            failures.append(
                f"{horizon} has {gap_values[horizon]} gaps over 15 minutes "
                f"(maximum {max_gap_values[horizon]} minutes)"
            )
        if unpaired_values[horizon] != 0:
            failures.append(
                f"{horizon} has {unpaired_values[horizon]} unpaired forecast timestamps"
            )
    if paired_timestamps != expected_forecasts:
        failures.append(f"{paired_timestamps}/{expected_forecasts} paired forecast timestamps")

    status = "FAIL" if failures else "PASS"
    start_date = start.date().isoformat()
    end_date = end.date().isoformat()
    return Criterion(
        3,
        status,
        f"Three-day replay for {device_id}, {start_date} to {end_date}: "
        f"{persisted_measurements}/{expected_measurements} test measurements; "
        f"{count_values['6h']} 6h and {count_values['24h']} 24h forecasts; "
        f"{paired_timestamps} paired timestamps."
        + (f" Issues: {'; '.join(failures)}." if failures else " Coverage checks passed."),
        "Measured from the isolated test-device database; see "
        "reports/success/03_forecast_coverage.json.",
    )


def _checked_retraining_case(root: Path) -> Criterion | None:
    """Use the sustained shift only after both the live reload and recovery are evidenced."""
    directory = "reports/development"
    gates = _read_json(root, f"{directory}/sustained_shift_gates.json")
    api = _read_json(root, f"{directory}/post_promotion.json")
    worker = _read_json(root, f"{directory}/post_promotion_worker.json")
    if not all((gates, api, worker)):
        return None
    try:
        promotion = next(
            check
            for check in gates["checks"]
            if check["time"] == api["promoted_at"]
            and check.get("reason") == "performance_degradation_triggered"
        )
        if len(promotion["decisions"]) != 2 or len(worker["persisted_metrics"]) != 2:
            return None
        decisions = {item["horizon"]: item for item in promotion["decisions"]}
        metrics = {item["horizon_h"]: item for item in worker["persisted_metrics"]}
        served = {
            row["horizon_h"]: row["version"] for row in api["forecasts_from_api"]["forecasts"]
        }
        if datetime.fromisoformat(worker["last_evaluation_at"]) <= datetime.fromisoformat(
            api["promoted_at"]
        ):
            return None
        drift = _finite_number(worker["drift_share"])
        if drift is None or not 0 <= drift <= 1:
            return None
        results = []
        for horizon in (6, 24):
            decision = decisions[f"{horizon}h"]
            metric = metrics[horizon]
            version = decision["challenger_version"]
            reference = _finite_number(api["by_horizon"][f"{horizon}h"]["original_reference_pp"])
            recovered_mae = _finite_number(metric["mae"])
            samples = _finite_number(metric["sample_count"])
            if (
                decision["gate_passed"] is not True
                or decision["promoted"] is not True
                or served[horizon] != version
                or metric["model_version"] != version
                or samples is None
                or samples < 96
                or reference is None
                or reference <= 0
                or recovered_mae is None
                or not 0 <= recovered_mae <= 1.2 * reference
            ):
                return None
            results.append(f"{horizon}h {recovered_mae:.2f} pp (limit {1.2 * reference:.2f})")
    except (KeyError, StopIteration, TypeError, ValueError):
        return None
    return Criterion(
        9,
        "PASS",
        f"Isolated sustained demand change triggered retraining with {drift:.0%} input drift. "
        f"Both challengers passed their gates and served via FastAPI. "
        f"Persisted 48-hour MAE returned to {', '.join(results)}.",
        "See [paired gate decisions](development/sustained_shift_gates.json) and "
        "[worker recovery metrics](development/post_promotion_worker.json).",
    )


def _criterion_9(root: Path) -> Criterion:
    current = _checked_retraining_case(root)
    if current is not None:
        return current
    evidence = _read_json(root, "reports/evidence/phase9_isolated_replay.json")
    if evidence is None:
        return Criterion(
            9,
            "NOT VERIFIED",
            "Structured isolated-replay evidence is missing.",
            "Expected reports/evidence/phase9_isolated_replay.json.",
        )
    checks = _finite_number(evidence.get("performance_checks_6h"))
    drift_reports = _finite_number(evidence.get("drift_reports"))
    events = _finite_number(evidence.get("retrain_events"))
    promoted = _finite_number(evidence.get("promoted_candidates"))
    persisted = _finite_number(evidence.get("messages_persisted"))
    sent = _finite_number(evidence.get("messages_sent"))
    reference = _finite_number(evidence.get("reference_mae_6h_pp"))
    threshold = _finite_number(evidence.get("retrain_threshold_6h_pp"))
    drift_share = _finite_number(evidence.get("latest_drift_share"))
    degraded_checks = evidence.get("first_two_degraded_checks_6h_pp")
    if (
        None
        in (
            checks,
            drift_reports,
            events,
            promoted,
            persisted,
            sent,
            reference,
            threshold,
            drift_share,
        )
        or not isinstance(degraded_checks, list)
        or len(degraded_checks) != 2
        or any(_finite_number(value) is None for value in degraded_checks)
    ):
        return Criterion(
            9, "NOT VERIFIED", "Isolated-replay evidence is incomplete.", "Malformed report."
        )
    return Criterion(
        9,
        "PARTIAL",
        f"Replay persisted {persisted:.0f}/{sent:.0f} messages; {checks:.0f} performance "
        f"checks; first two 6h MAEs "
        f"{float(degraded_checks[0]):.2f}/{float(degraded_checks[1]):.2f} "
        f"pp vs {threshold:.2f} pp threshold (reference {reference:.2f} pp); "
        f"{drift_reports:.0f} drift reports (latest share {drift_share:.2f}); "
        f"{events:.0f} retraining events; {promoted:.0f} candidates promoted.",
        "Isolated 21-day regime-change replay. Monitoring and rejection paths ran, "
        "but no candidate promoted or triggered an API reload; the full criterion "
        "therefore remains unmet.",
    )


def _criterion_2(root: Path) -> Criterion:
    stack = _check_full_stack_dashboard(root)
    if stack.status in {"PASS", "FAIL"}:
        return stack
    folder = "reports/success/dashboard"
    proof = _read_json(root, folder + "/latency.json")
    partial = Criterion(
        2,
        "PARTIAL",
        "Complete publish-to-browser evidence unavailable.",
        "Run scripts/check_dashboard_latency.py in an isolated stack.",
    )
    if not proof or not proof.get("samples") or proof.get("query_errors") != []:
        return partial
    samples = proof["samples"]
    required = {
        "Level %",
        "Volume (L)",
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
        "Last message age (s)",
        "Messages/min",
    }
    elapsed = []
    seen = set()
    try:
        for index, sample in enumerate(samples, 1):
            image = root / folder / f"publish-{index:02}.png"
            if not image.is_file() or not image.stat().st_size:
                return partial
            row, payload, fields = sample["sql"], sample["payload"], sample["grafana"]
            if not required.issubset(fields) or row["seq"] in seen:
                return partial
            if any(
                not isinstance(fields[k], list) or len(fields[k]) != 2 or fields[k][1] is None
                for k in required
            ):
                return partial
            seen.add(row["seq"])
            keys = ("device_id", "seq", "level_pct", "volume_l", "pump_on")
            if any(row[k] != payload[k] for k in keys):
                return partial
            ts = datetime.fromisoformat(payload["ts"])
            if datetime.fromisoformat(row["time"]) != ts:
                return partial
            stamp = int(ts.timestamp() * 1000)
            expected = {
                "Level %": row["level_pct"],
                "Actual level": row["level_pct"],
                "Volume (L)": row["volume_l"],
                "pump_now": int(row["pump_on"]),
            }
            if any(fields[k] != [stamp, v] for k, v in expected.items()):
                return partial
            if fields["state"] != [stamp // 60000 * 60000, "ON" if row["pump_on"] else "OFF"]:
                return partial
            if fields["history"][0] != stamp // 900000 * 900000 or not math.isclose(
                fields["history"][1], sample["history_average"], abs_tol=1e-6
            ):
                return partial
            db = float(sample["sql_observed_s"])
            view = float(sample["dashboard_observed_s"])
            if not (math.isfinite(view) and 0 <= db <= view):
                return partial
            elapsed.append(view)
    except (KeyError, TypeError, ValueError, IndexError):
        return partial
    return Criterion(
        2,
        "PASS" if max(elapsed) <= 5 and proof.get("passed") is True else "FAIL",
        f"Local synthetic MQTT to Grafana, {len(samples)} publishes, "
        f"maximum {max(elapsed):.3f} s. All FR-10 panels populated.",
        "See [SQL and browser evidence](success/dashboard/README.md). "
        "Cached-model history and a test alert were preloaded. Public transport excluded.",
    )


def _criterion_10(root: Path) -> Criterion:
    path = "reports/development/alert_path.json"
    evidence = _read_json(root, path) or {}
    required = {
        "LEVEL_CRITICAL",
        "LEVEL_LOW_PREDICTED",
        "ANOMALY_LEAK",
        "SENSOR_FROZEN",
        "PUMP_NO_FLOW",
    }
    recorded = {
        row.get("expected")
        for row in evidence.get("checks", [])
        if isinstance(row, dict) and row.get("passed") is True
    }
    if required.issubset(recorded):
        receipt_path = "reports/development/telegram_receipts.json"
        receipt = _read_json(root, receipt_path) or {}
        types = receipt.get("confirmed_types")
        if (
            isinstance(types, list)
            and all(isinstance(name, str) and name.strip() for name in types)
            and required.issubset(types)
            and receipt.get("test_id")
            and receipt.get("evidence")
        ):
            return Criterion(
                10,
                "PARTIAL",
                "The worker persisted the five required alert types. The recipient confirmed "
                f"{len(set(types))} distinct types in a separate synthetic Telegram test.",
                f"See {path} and {receipt_path}. Six-hour delivery lead still requires "
                "synchronized client receipt and crossing timestamps.",
            )
        return Criterion(
            10,
            "PARTIAL",
            "All five alert types were persisted by the API and worker during the isolated test. "
            "Receiving-client evidence is pending.",
            f"See {path}. Live verification requires Telegram message IDs, "
            "receiver timestamps, and screenshots.",
        )
    return Criterion(
        10,
        "PARTIAL",
        "Earlier live scenarios cover part of the required Telegram alert set.",
        "Record message IDs and phone screenshots for LEVEL_CRITICAL, "
        "LEVEL_LOW_PREDICTED, ANOMALY_LEAK, SENSOR_FROZEN, and PUMP_NO_FLOW.",
    )


def evaluate_criteria(root: Path = ROOT) -> list[Criterion]:
    """Evaluate criteria supported by machine-readable evidence; mark gaps explicitly."""
    return [
        _criterion_1(root),
        _criterion_2(root),
        _criterion_3(root),
        _criterion_4(root),
        _criterion_5(root),
        _criterion_6(root),
        _criterion_7(root),
        _criterion_8(root),
        _criterion_9(root),
        _criterion_10(root),
    ]


def render_report(root: Path = ROOT) -> str:
    criteria = evaluate_criteria(root)
    counts = {status: sum(item.status == status for item in criteria) for status in VALID_STATUSES}
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = [
        "# Project success-criteria evidence",
        "",
        f"Generated: `{generated_at}`",
        "",
        "Statuses are evidence-based: **PASS** meets the stated threshold, **PARTIAL** "
        "has some evidence but does not meet the full criterion, **FAIL** has measured "
        "evidence below threshold, and **NOT VERIFIED** means required evidence is absent.",
        "",
        f"**Summary:** {counts['PASS']} PASS | {counts['PARTIAL']} PARTIAL | "
        f"{counts['FAIL']} FAIL | {counts['NOT VERIFIED']} NOT VERIFIED.",
        "",
        "| # | Status | Measurement | Evidence / next step |",
        "|---:|---|---|---|",
    ]
    for item in criteria:
        measurement = item.measurement.replace("|", "\\|")
        evidence = item.evidence.replace("|", "\\|")
        lines.append(f"| {item.number} | **{item.status}** | {measurement} | {evidence} |")
    lines.extend(
        [
            "",
            "Each result applies to the run and conditions described in its evidence.",
        ]
    )
    for path, label in (
        ("reports/development/README.md", "Detailed development results"),
        ("reports/success_criteria_notes.md", "Earlier validation and experiments"),
    ):
        if (root / path).is_file():
            lines.append(f"- [{label}]({Path(path).relative_to('reports').as_posix()})")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Project root containing reports/ evidence.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPORT_PATH,
        help="Output path relative to --root unless absolute.",
    )
    args = parser.parse_args()
    output_path = args.output if args.output.is_absolute() else args.root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_report(args.root), encoding="utf-8")
    print(f"Wrote success-criteria report: {output_path}")


if __name__ == "__main__":
    main()
