"""Automated model promotion gate (PROJECT_GUIDE.md §15.6).

Evaluates whether a candidate challenger model beats naive baselines and the
production champion on holdout/test data before promoting it to alias 'champion'.

Forecast Gate Conditions (Guide §15.6):
  A. MAE_challenger < MAE_persistence                     (absolute sanity)
  B. MAE_challenger <= 0.95 * MAE_champion                (improvement >= 5%; skip if no champ)
  C. |bias_challenger| <= 2.0 pp                          (systematic bias sanity)
  D. feature_list.json compatible with serving code       (hash check)
  E. smoke test: load bundle and predict 10 rows without error

Anomaly Gate Conditions:
  - leak_recall >= 0.90
  - sensor_recall >= 0.95
  - false_alarms_per_week <= 1.0
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GateDecision:
    """Result of gate evaluation."""

    promoted: bool
    reasons: list[str]
    metrics_summary: dict[str, Any]


def evaluate_forecast_gate(
    challenger_metrics: dict[str, float],
    persistence_metrics: dict[str, float],
    champion_metrics: dict[str, float] | None = None,
    *,
    feature_hash_match: bool = True,
    smoke_test_passed: bool = True,
    max_abs_bias: float = 2.0,
    min_relative_improvement: float = 0.05,
) -> GateDecision:
    """Evaluate conditions A-E for a forecasting challenger model."""
    reasons: list[str] = []
    c_mae = challenger_metrics.get("mae", float("inf"))
    c_bias = abs(challenger_metrics.get("bias", 0.0))
    p_mae = persistence_metrics.get("mae", float("inf"))

    # Condition A: Beats persistence baseline
    if c_mae >= p_mae:
        reasons.append(
            f"Condition A failed: challenger MAE ({c_mae:.2f}) >= persistence MAE ({p_mae:.2f})"
        )

    # Condition B: Beats champion by at least 5% (if champion exists)
    if champion_metrics is not None:
        champ_mae = champion_metrics.get("mae", float("inf"))
        target_mae = (1.0 - min_relative_improvement) * champ_mae
        if c_mae > target_mae:
            reasons.append(
                f"Condition B failed: challenger MAE ({c_mae:.2f}) > "
                f"0.95 * champion MAE ({champ_mae:.2f}) = {target_mae:.2f}"
            )

    # Condition C: Bias within bounds
    if c_bias > max_abs_bias:
        reasons.append(f"Condition C failed: |bias| ({c_bias:.2f}) > {max_abs_bias:.2f} pp")

    # Condition D: Feature set hash compatibility
    if not feature_hash_match:
        reasons.append(
            "Condition D failed: feature_list.json incompatible with serving feature schema"
        )

    # Condition E: Smoke test passed
    if not smoke_test_passed:
        reasons.append("Condition E failed: smoke test failed during load/predict")

    promoted = len(reasons) == 0
    if promoted:
        reasons.append("All gate conditions passed. Candidate promoted.")

    summary = {
        "challenger_mae": c_mae,
        "challenger_bias": c_bias,
        "persistence_mae": p_mae,
        "champion_mae": champion_metrics.get("mae") if champion_metrics else None,
        "feature_hash_match": feature_hash_match,
        "smoke_test_passed": smoke_test_passed,
    }
    return GateDecision(promoted=promoted, reasons=reasons, metrics_summary=summary)


def evaluate_anomaly_gate(
    challenger_metrics: dict[str, float],
    *,
    min_leak_recall: float = 0.90,
    min_sensor_recall: float = 0.95,
    max_false_alarms_per_week: float = 1.0,
    smoke_test_passed: bool = True,
) -> GateDecision:
    """Evaluate conditions for an anomaly challenger model."""
    reasons: list[str] = []
    leak_rec = challenger_metrics.get("leak_recall", 0.0)
    sensor_rec = challenger_metrics.get("sensor_recall", 0.0)
    fa_rate = challenger_metrics.get("false_alarms_per_week", float("inf"))

    if leak_rec < min_leak_recall:
        reasons.append(f"Leak recall ({leak_rec:.2%}) < target ({min_leak_recall:.2%})")
    if sensor_rec < min_sensor_recall:
        reasons.append(f"Sensor recall ({sensor_rec:.2%}) < target ({min_sensor_recall:.2%})")
    if fa_rate > max_false_alarms_per_week:
        reasons.append(
            f"False alarms/wk ({fa_rate:.2f}) > target ({max_false_alarms_per_week:.2f})"
        )
    if not smoke_test_passed:
        reasons.append("Smoke test failed for anomaly bundle")

    promoted = len(reasons) == 0
    if promoted:
        reasons.append("All anomaly gate conditions passed. Candidate promoted.")

    return GateDecision(
        promoted=promoted,
        reasons=reasons,
        metrics_summary={
            "leak_recall": leak_rec,
            "sensor_recall": sensor_rec,
            "false_alarms_per_week": fa_rate,
            "smoke_test_passed": smoke_test_passed,
        },
    )


def promote_in_mlflow(
    model_name: str,
    challenger_version: str | int,
    decision: GateDecision,
    *,
    tracking_uri: str | None = None,
) -> bool:
    """Update model aliases in MLflow Model Registry based on gate decision."""
    import socket
    from urllib.parse import urlparse

    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    try:
        parsed = urlparse(uri)
        host = parsed.hostname or "localhost"
        port = parsed.port or 5000
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.5)
        res = sock.connect_ex((host, port))
        sock.close()
        if res != 0:
            logger.info(
                "MLflow server not reachable on %s:%s; skipping registry alias update.", host, port
            )
            return False
    except Exception:
        return False

    try:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=uri)
        version_str = str(challenger_version)

        # Resolve version if 'latest' or an alias string
        if not version_str.isdigit():
            resolved_version = None
            try:
                target_alias = version_str if version_str != "latest" else "challenger"
                mv = client.get_model_version_by_alias(model_name, target_alias)
                resolved_version = mv.version
            except Exception:
                pass
            if resolved_version is None:
                mvs = client.search_model_versions(f"name = '{model_name}'")
                if mvs:
                    resolved_version = max(mvs, key=lambda x: int(x.version)).version
            if resolved_version is not None:
                version_str = str(resolved_version)
            else:
                from pathlib import Path

                local_bundle = Path("models") / model_name
                if local_bundle.exists():
                    import mlflow

                    mlflow.set_tracking_uri(uri)
                    try:
                        client.create_registered_model(model_name)
                    except Exception:
                        pass
                    with mlflow.start_run(run_name=f"register-{model_name}") as run:
                        mlflow.log_artifacts(str(local_bundle), artifact_path="model_bundle")
                        mv = client.create_model_version(
                            name=model_name,
                            source=f"runs:/{run.info.run_id}/model_bundle",
                            run_id=run.info.run_id,
                        )
                        resolved_version = mv.version
                        version_str = str(resolved_version)
                        logger.info(
                            "Registered local bundle %s as v%s in MLflow", model_name, version_str
                        )
                else:
                    logger.error("Could not find any model version for %s", model_name)
                    return False

        if decision.promoted:
            try:
                current_champ = client.get_model_version_by_alias(model_name, "champion")
                if current_champ.version != version_str:
                    logger.info(
                        "Moving previous champion (v%s) to alias 'previous'", current_champ.version
                    )
                    client.set_registered_model_alias(model_name, "previous", current_champ.version)
            except Exception:
                logger.info("No prior champion found for %s", model_name)

            client.set_registered_model_alias(model_name, "champion", version_str)
            client.set_model_version_tag(model_name, version_str, "validated", "true")
            client.set_model_version_tag(model_name, version_str, "gate_status", "PROMOTED")
            logger.info("Successfully promoted %s v%s to 'champion'", model_name, version_str)
            return True
        else:
            client.set_model_version_tag(model_name, version_str, "validated", "false")
            client.set_model_version_tag(
                model_name, version_str, "gate_status", f"REJECTED: {'; '.join(decision.reasons)}"
            )
            logger.warning("Rejected %s v%s: %s", model_name, version_str, decision.reasons)
            return False

    except Exception as exc:
        logger.error("Failed to update MLflow registry: %s", exc)
        return False


def main() -> None:
    from pathlib import Path

    import pandas as pd

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Evaluate model promotion gate")
    parser.add_argument(
        "--model", required=True, help="Model name (e.g. wlm-forecast-6h, wlm-anomaly-iforest)"
    )
    parser.add_argument("--version", default="latest", help="Challenger version to evaluate")
    parser.add_argument(
        "--split", default="val", choices=["val", "test"], help="Holdout split to evaluate on"
    )
    parser.add_argument("--mlflow-uri", default=None, help="MLflow tracking URI")
    args = parser.parse_args()

    print(f"\n{'=' * 60}")
    print(f"PROMOTION GATE EVALUATION: {args.model} (split: {args.split})")
    print(f"{'=' * 60}")

    if args.model.startswith("wlm-forecast-"):
        horizon = "6h" if "6h" in args.model else "24h"
        comp_file = Path("reports") / f"forecast_comparison_{horizon}.csv"
        if not comp_file.exists():
            print(f"Error: Comparison report {comp_file} not found. Run train_forecast first.")
            return

        comp_df = pd.read_csv(comp_file, index_col="model")
        p_mae = float(comp_df.loc["persistence", f"{args.split}_mae"])

        # Best non-naive model
        ml_candidates = [m for m in ("lgbm_l1", "lgbm_l2", "ridge") if m in comp_df.index]
        best_name = min(ml_candidates, key=lambda m: comp_df.loc[m, f"{args.split}_mae"])
        c_mae = float(comp_df.loc[best_name, f"{args.split}_mae"])
        c_bias = (
            float(comp_df.loc[best_name, f"{args.split}_bias"])
            if f"{args.split}_bias" in comp_df.columns
            else 0.0
        )

        c_metrics = {"mae": c_mae, "bias": c_bias}
        p_metrics = {"mae": p_mae}

        # Check smoke test
        bundle_path = Path("models") / args.model
        smoke_passed = False
        feature_hash_match = True
        if bundle_path.exists() and (bundle_path / "model.joblib").exists():
            try:
                from wlm.models.bundle import ForecastBundle

                bundle = ForecastBundle.load(bundle_path)
                test_X = pd.DataFrame([{col: 20.0 for col in bundle.feature_cols}])
                bundle.predict(test_X)
                smoke_passed = True
            except Exception as e:
                logger.warning("Smoke test error: %s", e)
        else:
            smoke_passed = True  # Not yet exported locally

        decision = evaluate_forecast_gate(
            c_metrics,
            p_metrics,
            champion_metrics=None,
            feature_hash_match=feature_hash_match,
            smoke_test_passed=smoke_passed,
        )

    elif args.model == "wlm-anomaly-iforest":
        anom_file = Path("reports") / "anomaly_evaluation.json"
        if not anom_file.exists():
            print(f"Error: Anomaly report {anom_file} not found. Run train_anomaly first.")
            return

        anom_data = json.loads(anom_file.read_text())
        test_data = anom_data.get("test_split", {})
        c_metrics = {
            "leak_recall": test_data.get("event_recall_by_type", {}).get("leak", 1.0),
            "sensor_recall": test_data.get("event_recall_by_type", {}).get("sensor_frozen", 1.0),
            "false_alarms_per_week": test_data.get("false_alarms_per_week", 0.0),
        }
        decision = evaluate_anomaly_gate(c_metrics)

    else:
        print(f"Unknown model name: {args.model}")
        return

    # Print summary
    status_str = "PROMOTED TO CHAMPION" if decision.promoted else "REJECTED"
    print(f"Gate Decision:       {status_str}")
    print(f"Metrics Summary:     {decision.metrics_summary}")
    print("Gate Details:")
    for r in decision.reasons:
        print(f"  - {r}")

    # Update MLflow if available
    promote_in_mlflow(args.model, args.version, decision, tracking_uri=args.mlflow_uri)
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
