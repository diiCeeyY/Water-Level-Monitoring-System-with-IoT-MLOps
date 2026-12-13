"""Read-only comparison of served versions, champion aliases and open forecast runs."""

import hashlib
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pyarrow.parquet as parquet
from mlflow import MlflowClient


def audit_reference(client, alias):
    """Check the actual registry artifact without deserializing executable model code."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(client.download_artifacts(alias.run_id, "model_bundle", tmp))
        metadata = json.loads((root / "metadata.json").read_text())
        extra = metadata.get("extra", {})
        window = extra.get("training_window") or {}
        reference = root / "reference_features.parquet"
        manifest = extra.get("reference_manifest") or {}
        if not reference.is_file():
            return {"valid": False, "reason": "Missing reference parquet"}
        info = parquet.ParquetFile(reference)
        columns = info.schema_arrow.names
        digest = hashlib.sha256(reference.read_bytes()).hexdigest()
        valid = (
            metadata.get("model_name") == alias.name
            and digest == manifest.get("sha256")
            and columns == manifest.get("feature_schema")
            and hashlib.sha256(json.dumps(columns, separators=(",", ":")).encode()).hexdigest()
            == manifest.get("feature_schema_sha256")
            and info.metadata.num_rows == manifest.get("rows") == window.get("reference_rows")
            and bool(window.get("first_origin") and window.get("last_origin"))
        )
        return dict(valid=valid, training_window=window, sha256=digest)


def main():
    api = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
    client = MlflowClient(tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    response = httpx.get(f"{api.rstrip('/')}/v1/models", timeout=5)
    response.raise_for_status()
    models = []
    for item in response.json()["models"]:
        alias = client.get_model_version_by_alias(item["model"], "champion")
        record = dict(
            **item, champion=alias.version, matches=str(alias.version) == str(item["version"])
        )
        if item["model"].startswith("wlm-forecast-"):
            record["reference"] = audit_reference(client, alias)
        models.append(record)
    experiment = client.get_experiment_by_name("wlm-forecast")
    if experiment is None:
        raise RuntimeError("Forecast experiment missing")
    all_runs = {}
    token = None
    while True:
        page = client.search_runs([experiment.experiment_id], page_token=token)
        all_runs.update((run.info.run_id, run) for run in page)
        token = page.token
        if not token:
            break
    runs = []
    counts = Counter()
    for run in all_runs.values():
        parent_id = run.data.tags.get("mlflow.parentRunId")
        parent = all_runs.get(parent_id) if parent_id else None
        owner = parent or run
        horizon = owner.data.params.get("horizon") or owner.data.tags.get("horizon")
        if run.info.status == "FINISHED":
            counts[horizon or "unknown"] += 1
        if run.info.status == "RUNNING":
            runs.append(
                dict(
                    run_id=run.info.run_id,
                    started=datetime.fromtimestamp(
                        run.info.start_time / 1000, timezone.utc
                    ).isoformat(),
                    parent=parent_id,
                    horizon=horizon,
                )
            )
    print(
        json.dumps(
            dict(
                checked_utc=datetime.now(timezone.utc).isoformat(),
                models=models,
                running=runs,
                finished_by_horizon=dict(counts),
            ),
            indent=2,
        )
    )
    if (
        runs
        or {m["model"] for m in models}
        != {"wlm-forecast-6h", "wlm-forecast-24h", "wlm-anomaly-iforest"}
        or not all(m["matches"] and m.get("reference", {}).get("valid", True) for m in models)
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
