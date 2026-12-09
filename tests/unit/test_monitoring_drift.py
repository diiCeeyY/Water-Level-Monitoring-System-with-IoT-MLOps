from __future__ import annotations

import pytest

from wlm.monitoring.drift import DriftResult, parse_result, run_data_drift


def _evidently_result(*, drifted: float = 2.0, share: float = 0.5, tested: int = 4) -> dict:
    metrics = [
        {
            "config": {"type": "evidently:metric_v2:DriftedColumnsCount"},
            "value": {"count": drifted, "share": share},
        }
    ]
    metrics.extend(
        {"config": {"type": "evidently:metric_v2:ValueDrift", "column": f"feature_{i}"}}
        for i in range(tested)
    )
    return {"metrics": metrics, "tests": []}


def test_parse_result_reads_frozen_evidently_drift_summary():
    assert parse_result(_evidently_result()) == DriftResult(0.5, 2, 4)


@pytest.mark.parametrize(
    "result",
    [
        {},
        {"metrics": []},
        _evidently_result(drifted=3.0, share=0.5),
        _evidently_result(tested=0),
    ],
)
def test_parse_result_rejects_missing_or_inconsistent_summary(result):
    with pytest.raises(ValueError):
        parse_result(result)


def test_run_data_drift_rejects_mismatched_features_before_importing_evidently():
    import pandas as pd

    current = pd.DataFrame({"level": [10.0, 20.0]})
    reference = pd.DataFrame({"flow": [1.0, 2.0]})

    with pytest.raises(ValueError, match="same feature columns"):
        run_data_drift(current, reference)
