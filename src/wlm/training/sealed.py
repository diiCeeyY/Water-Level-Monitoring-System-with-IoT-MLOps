"""Guards for preserving the sealed holdout boundary."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, TypeVar

T = TypeVar("T")


class MlflowTagClient(Protocol):
    def get_run(self, run_id: str) -> Any: ...

    def set_tag(self, run_id: str, key: str, value: str) -> None: ...


def ensure_not_sealed_training_data(
    path: str | Path, *, project_root: str | Path | None = None
) -> None:
    """Reject sealed holdout paths before any training or tuning code reads them."""
    root = Path(project_root or Path.cwd()).resolve()
    sealed_root = (root / "data" / "sealed").resolve()
    data_path = Path(path)
    if not data_path.is_absolute():
        data_path = root / data_path
    resolved = data_path.resolve()
    try:
        resolved.relative_to(sealed_root)
    except ValueError:
        return
    raise ValueError(f"Training cannot read sealed holdout data: {path}")


def evaluate_sealed_once(
    run_ids: Sequence[str],
    score_fn: Callable[[], T],
    *,
    client: MlflowTagClient | None = None,
) -> T:
    """Claim the sealed evaluation for every candidate run before scoring it."""
    if not run_ids or len(set(run_ids)) != len(run_ids):
        raise ValueError("Provide a non-empty list of unique MLflow run IDs.")
    if client is None:
        from mlflow import MlflowClient

        client = MlflowClient()

    for run_id in run_ids:
        tags = client.get_run(run_id).data.tags
        if tags.get("sealed_eval_started") == "true" or tags.get("sealed_eval_done") == "true":
            raise RuntimeError(f"Sealed holdout already claimed for MLflow run {run_id}.")

    for run_id in run_ids:
        client.set_tag(run_id, "sealed_eval_started", "true")
        client.set_tag(run_id, "sealed_eval_status", "started")

    try:
        result = score_fn()
    except Exception:
        for run_id in run_ids:
            client.set_tag(run_id, "sealed_eval_status", "failed")
        raise

    for run_id in run_ids:
        client.set_tag(run_id, "sealed_eval_done", "true")
        client.set_tag(run_id, "sealed_eval_status", "completed")
    return result
