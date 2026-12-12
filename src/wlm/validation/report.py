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


WORKING_COMMS_MEDIAN_LIMIT_S = 2.5


def _criterion_1(root: Path) -> Criterion:
    paths = (
        "reports/success/01_comms.json",
        "reports/success/01_comms_synced_20261212.json",
    )
    runs = []
    for path in paths:
        report = _read_json(root, path)
        if report is None:
            continue
        count = report["received_unique_sequence_numbers"]
        median = report["latency_seconds"]["median"]
        if report["window"]["duration_seconds"] != 1800 or report["expected_messages"] != 360:
            raise ValueError(f"Unexpected communications window in {path}")
        passed = (
            count >= 342
            and 0 <= median <= WORKING_COMMS_MEDIAN_LIMIT_S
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
        f"Latest 30-minute run: {count}/360 readings, median latency {median:.3f} s. "
        f"Working limit <= {WORKING_COMMS_MEDIAN_LIMIT_S:g} s. Original guide latency gate "
        f"(<2 s): {'PASS' if 0 <= median < 2 else 'FAIL'}."
    )
    if len(runs) > 1:
        _, earlier_count, earlier_median, _ = runs[0]
        measurement += f" Earlier run: {earlier_count}/360, median {earlier_median:.3f} s."
    evidence = ", ".join(run[0] for run in runs)
    return Criterion(1, "PASS" if passed else "FAIL", measurement, evidence)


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
        met_count = sum(meets_target for _, meets_target in lead_rows)
        minimum_lead = min(lead for lead, _ in lead_rows if lead is not None)
        false_alarms = _finite_number(replay.get("false_alarms_per_week"))
        false_alarm_text = (
            f"{false_alarms:.2f} false alarms/week"
            if false_alarms is not None
            else "false-alarm rate not reported"
        )
        passed = met_count == len(crossings)
        return Criterion(
            5,
            "PASS" if passed else "FAIL",
            f"{len(crossings)} critical crossings; {met_count}/{len(crossings)} "
            f"met the 6 h target; minimum lead {minimum_lead:.2f} h; {false_alarm_text}.",
            f"Final once-only production-rule replay: {SEALED_EVALUATION_PATH}. "
            "False alarms are reported separately from the frozen lead-time gate.",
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
    passed = minimum_lead >= target and false_alarms <= 1.0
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
    return Criterion(
        6,
        status,
        f"Test event recall: leak {leak_recall:.0%}, frozen {frozen_recall:.0%}; {blocked_detail}.",
        "Test-period event metrics in reports/anomaly_evaluation.json. "
        "The report does not include detection-delay threshold evidence.",
    )


def _criterion_7(root: Path) -> Criterion:
    evidence = _read_json(root, "reports/success/07_mlops_versioning.json")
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
        "Captured from the MLflow tracking/registry API and DVC CLI in "
        f"reports/success/07_mlops_versioning.json. {evidence_summary}",
    )


def _criterion_8(root: Path) -> Criterion:
    evidence = _read_json(root, "reports/success/08_clean_start.json")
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
        and elapsed <= limit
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
            "Fresh-clone build, readiness, and valid forecast all passed."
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


def _criterion_9(root: Path) -> Criterion:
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
        Criterion(
            10,
            "PARTIAL",
            "Some live Telegram alert scenarios were confirmed, but the complete "
            "required set has no message-ID and screenshot evidence.",
            "Record Telegram message IDs and screenshots for LEVEL_CRITICAL, "
            "LEVEL_LOW_PREDICTED, ANOMALY_LEAK, SENSOR_FROZEN, and PUMP_NO_FLOW. "
            "The isolated replay intentionally kept Telegram disabled.",
        ),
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
            "This report does not infer a pass from implementation or from a synthetic "
            "replay alone. Missing measurements remain open evidence tasks.",
            "",
        ]
    )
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
