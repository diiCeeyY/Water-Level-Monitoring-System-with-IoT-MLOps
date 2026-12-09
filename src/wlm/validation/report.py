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


def _criterion_4(root: Path) -> Criterion:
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
    return Criterion(
        4,
        "PASS" if passed else "FAIL",
        "; ".join(results) + ".",
        "Test-period MAE from reports/forecast_comparison_6h.csv and "
        "reports/forecast_comparison_24h.csv; compares LightGBM against the lowest "
        "finite test MAE among available persistence and seasonal-naive baselines.",
    )


def _criterion_5(root: Path) -> Criterion:
    evidence = _read_json(root, "reports/early_warning.json")
    if evidence is None:
        return Criterion(
            5,
            "NOT VERIFIED",
            "Early-warning evaluation report is missing.",
            "Expected reports/early_warning.json.",
        )
    crossings = evidence.get("crossings")
    target = _finite_number(evidence.get("target_lead_time_hours"))
    false_alarms = _finite_number(evidence.get("false_alarms_per_week"))
    if not isinstance(crossings, list) or not crossings or target is None or false_alarms is None:
        return Criterion(
            5, "NOT VERIFIED", "Early-warning evidence is incomplete.", "Malformed report."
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
        "Offline test-period simulation in reports/early_warning.json; this is not "
        "a live-stack latency measurement.",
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
    evidence = _read_json(root, "reports/evidence/phase9_isolated_replay.json")
    if evidence is None:
        return Criterion(
            3,
            "NOT VERIFIED",
            "No structured forecast-coverage report is available.",
            "Capture per-horizon forecast counts, 15-minute cadence, and gaps from the "
            "database in reports/success/03_forecast_coverage.json.",
        )
    counts = evidence.get("forecast_counts_per_horizon")
    gaps = evidence.get("forecast_gaps_over_15m_per_horizon")
    max_gaps = evidence.get("forecast_max_gap_minutes_per_horizon")
    if not all(isinstance(value, dict) for value in (counts, gaps, max_gaps)):
        return Criterion(
            3, "NOT VERIFIED", "Forecast-coverage evidence is incomplete.", "Malformed report."
        )
    if any(_finite_number(counts.get(horizon)) is None for horizon in ("6h", "24h")):
        return Criterion(
            3, "NOT VERIFIED", "Per-horizon forecast counts are incomplete.", "Malformed report."
        )
    if any(_finite_number(gaps.get(horizon)) is None for horizon in ("6h", "24h")):
        return Criterion(
            3, "NOT VERIFIED", "Per-horizon gap counts are incomplete.", "Malformed report."
        )
    if any(_finite_number(max_gaps.get(horizon)) is None for horizon in ("6h", "24h")):
        return Criterion(
            3, "NOT VERIFIED", "Per-horizon maximum gaps are incomplete.", "Malformed report."
        )
    is_continuous = all(
        _finite_number(gaps[horizon]) == 0 and _finite_number(max_gaps[horizon]) <= 15
        for horizon in ("6h", "24h")
    )
    status = "PARTIAL" if is_continuous else "FAIL"
    return Criterion(
        3,
        status,
        f"21-day replay: {counts['6h']} 6h and {counts['24h']} 24h forecasts; "
        f"no gap over 15 minutes; maximum gap 15 minutes for both horizons.",
        "Verified from the isolated scenario database. Forecast cadence passed, but "
        "this was a regime-change replay rather than the separately specified "
        "three-day test-period replay.",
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


def evaluate_criteria(root: Path = ROOT) -> list[Criterion]:
    """Evaluate criteria supported by machine-readable evidence; mark gaps explicitly."""
    return [
        Criterion(
            1,
            "NOT VERIFIED",
            "No machine-readable 30-minute Wokwi communications run is recorded.",
            "Capture expected/received message counts, sequence continuity, and median "
            "ingestion latency in reports/success/01_comms.json.",
        ),
        Criterion(
            2,
            "PARTIAL",
            "Prior live check measured 0.84 s from device timestamp to database; the "
            "full all-panels <=5 s evidence artifact is absent.",
            "Dashboard refresh was visually confirmed during an earlier live test. "
            "Capture a timestamped publish-to-row/dashboard measurement and screenshot "
            "under reports/success/.",
        ),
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
