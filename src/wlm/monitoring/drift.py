from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DRIFT_FEATURES = (
    "level",
    "outflow_lph_6h",
    "outflow_lph_24h",
    "max_hourly_outflow_24h",
    "net_rate_pph_6h",
    "pump_frac_6h",
    "expected_outflow_next24h_L",
    "valid_frac_1h",
)


@dataclass(frozen=True)
class FeatureDriftResult:
    feature: str
    test_method: str
    statistic: float
    threshold: float
    drift_detected: bool


@dataclass(frozen=True)
class DriftResult:
    drift_share: float
    n_drifted: int
    n_tested: int
    feature_results: tuple[FeatureDriftResult, ...] = ()


def parse_result(result: Mapping[str, object]) -> DriftResult:
    """Parse Evidently 0.7 DataDriftPreset output."""
    metrics = result.get("metrics")
    if not isinstance(metrics, list):
        raise ValueError("Evidently result must contain a metrics list.")

    drift_summaries = []
    feature_results: list[FeatureDriftResult] = []
    for metric in metrics:
        if not isinstance(metric, Mapping):
            raise ValueError("Each Evidently metric must be a mapping.")
        config = metric.get("config")
        if not isinstance(config, Mapping):
            raise ValueError("Each Evidently metric must contain a config mapping.")
        metric_type = config.get("type")
        if metric_type == "evidently:metric_v2:DriftedColumnsCount":
            drift_summaries.append(metric)
        elif metric_type == "evidently:metric_v2:ValueDrift":
            column = config.get("column")
            method = config.get("method")
            try:
                statistic = float(metric["value"])
                threshold = float(config["threshold"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "Evidently feature drift result must include numeric values."
                ) from exc
            if (
                not isinstance(column, str)
                or not isinstance(method, str)
                or not math.isfinite(statistic)
                or not math.isfinite(threshold)
            ):
                raise ValueError("Evidently feature drift result has invalid values.")
            if "p_value" in method.lower():
                drift_detected = statistic < threshold
            elif "distance" in method.lower():
                drift_detected = statistic > threshold
            else:
                raise ValueError(f"Unsupported Evidently drift test method: {method}")
            feature_results.append(
                FeatureDriftResult(
                    feature=column,
                    test_method=method,
                    statistic=statistic,
                    threshold=threshold,
                    drift_detected=drift_detected,
                )
            )

    if len(drift_summaries) != 1:
        raise ValueError(
            "Expected exactly one Evidently DriftedColumnsCount metric; "
            f"found {len(drift_summaries)}."
        )
    if not feature_results:
        raise ValueError("Evidently result contains no tested feature columns.")

    value = drift_summaries[0].get("value")
    if not isinstance(value, Mapping) or "count" not in value or "share" not in value:
        raise ValueError("Evidently drift summary must contain count and share values.")
    try:
        count_value = float(value["count"])
        drift_share = float(value["share"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Evidently drift count and share must be numeric.") from exc
    if (
        not math.isfinite(count_value)
        or not count_value.is_integer()
        or not math.isfinite(drift_share)
        or not 0.0 <= drift_share <= 1.0
    ):
        raise ValueError("Evidently drift count/share values are outside valid bounds.")

    n_drifted = int(count_value)
    tested_columns = len(feature_results)
    if (
        n_drifted > tested_columns
        or sum(result.drift_detected for result in feature_results) != n_drifted
        or not math.isclose(drift_share, n_drifted / tested_columns, rel_tol=1e-9, abs_tol=1e-9)
    ):
        raise ValueError("Evidently drift summary is inconsistent with tested columns.")
    return DriftResult(
        drift_share=drift_share,
        n_drifted=n_drifted,
        n_tested=tested_columns,
        feature_results=tuple(feature_results),
    )


def run_data_drift(
    current: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    report_path: str | Path | None = None,
) -> DriftResult:
    """Compare current features against the champion model's reference features."""
    if current.empty or reference.empty:
        raise ValueError("Current and reference feature data must both contain rows.")
    if current.columns.has_duplicates or reference.columns.has_duplicates:
        raise ValueError("Current and reference feature columns must be unique.")
    if set(current.columns) != set(reference.columns):
        raise ValueError("Current and reference data must contain the same feature columns.")

    from evidently import Report
    from evidently.presets import DataDriftPreset

    snapshot = Report([DataDriftPreset()]).run(current, reference)
    if report_path is not None:
        output_path = Path(report_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(output_path))
    return parse_result(snapshot.dict())
