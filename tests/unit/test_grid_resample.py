import pandas as pd
import pytest

from wlm.features.grid import resample_to_grid


def _measurements(rows):
    return pd.DataFrame(
        [
            {
                "device_id": "tank-01",
                "ts": timestamp,
                "level_pct": level,
                "volume_l": level * 10,
                "pump_on": pump,
                "sensor_ok": valid,
            }
            for timestamp, level, pump, valid in rows
        ]
    )


def test_grid_uses_right_edge_label_and_median_of_valid_readings():
    raw = _measurements(
        [
            ("2026-07-01T00:01:00Z", 20.0, False, True),
            ("2026-07-01T00:14:00Z", 22.0, True, True),
            ("2026-07-01T00:15:00Z", 100.0, False, False),
            ("2026-07-01T00:16:00Z", 80.0, False, True),
        ]
    )

    grid = resample_to_grid(raw)

    assert grid["time"].tolist() == [
        pd.Timestamp("2026-07-01T00:15:00Z"),
        pd.Timestamp("2026-07-01T00:30:00Z"),
    ]
    assert grid["level"].tolist() == [21.0, 80.0]
    assert grid["volume_l"].tolist() == [210.0, 800.0]
    assert grid.loc[0, "valid_count"] == 2
    assert grid.loc[0, "message_count"] == 3
    assert grid.loc[0, "pump_frac"] == pytest.approx(1 / 3)


def test_grid_keeps_empty_intervals_and_tracks_completeness():
    raw = _measurements(
        [
            ("2026-07-01T00:01:00Z", 20.0, False, True),
            ("2026-07-01T00:31:00Z", 21.0, False, True),
        ]
    )

    grid = resample_to_grid(raw)

    assert grid["time"].tolist() == [
        pd.Timestamp("2026-07-01T00:15:00Z"),
        pd.Timestamp("2026-07-01T00:30:00Z"),
        pd.Timestamp("2026-07-01T00:45:00Z"),
    ]
    assert grid["message_count"].tolist() == [1, 0, 1]
    assert grid["valid_frac"].tolist() == pytest.approx([1 / 15, 0, 1 / 15])
    assert pd.isna(grid.loc[1, "level"])


def test_grid_rejects_duplicate_device_timestamps():
    raw = _measurements(
        [
            ("2026-07-01T00:01:00Z", 20.0, False, True),
            ("2026-07-01T00:01:00Z", 21.0, False, True),
        ]
    )

    with pytest.raises(ValueError, match="unique per device"):
        resample_to_grid(raw)
