import numpy as np
import pandas as pd
from scripts.evaluate_crossing_risk_followup import crossing_labels


def test_crossing_labels_use_24_hour_window_and_exclude_issue_time() -> None:
    crossing = pd.Timestamp("2026-01-02T00:00:00Z")
    issue_times = pd.Series(
        pd.to_datetime(
            [
                "2026-01-01T00:00:00Z",
                "2026-01-01T01:00:00Z",
                "2026-01-02T00:00:00Z",
                "2026-01-02T00:01:00Z",
            ],
            utc=True,
        )
    )

    labels = crossing_labels(issue_times, [crossing])

    np.testing.assert_array_equal(labels, [1, 1, 0, 0])
