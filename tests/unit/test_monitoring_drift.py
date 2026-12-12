from __future__ import annotations

import pytest

from wlm.monitoring.drift import (
    FeatureDriftResult,
    parse_result,
    run_data_drift,
)


def _evidently_result(*, drifted: float = 2.0, share: float = 0.5, tested: int = 4) -> dict:
    metrics = [
        {
            "config": {"type": "evidently:metric_v2:DriftedColumnsCount"},
            "value": {"count": drifted, "share": share},
        }
    ]
    metrics.extend(
        {
            "config": {
                "type": "evidently:metric_v2:ValueDrift",
                "column": f"feature_{i}",
                "method": "Wasserstein distance (normed)",
                "threshold": 0.1,
            },
            "value": 0.2 if i < drifted else 0.05,
        }
        for i in range(tested)
    )
    return {"metrics": metrics, "tests": []}


def test_parse_result_reads_frozen_evidently_drift_summary():
    result = parse_result(_evidently_result())
    assert result.drift_share == 0.5
    assert result.n_drifted == 2
    assert result.n_tested == 4
    assert [feature.feature for feature in result.feature_results if feature.drift_detected] == [
        "feature_0",
        "feature_1",
    ]


def test_parse_result_uses_p_value_direction_for_categorical_tests():
    result = parse_result(
        {
            "metrics": [
                {
                    "config": {"type": "evidently:metric_v2:DriftedColumnsCount"},
                    "value": {"count": 1.0, "share": 1.0},
                },
                {
                    "config": {
                        "type": "evidently:metric_v2:ValueDrift",
                        "column": "category",
                        "method": "chi-square p_value",
                        "threshold": 0.05,
                    },
                    "value": 0.01,
                },
            ]
        }
    )
    assert result.feature_results == (
        FeatureDriftResult("category", "chi-square p_value", 0.01, 0.05, True),
    )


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
