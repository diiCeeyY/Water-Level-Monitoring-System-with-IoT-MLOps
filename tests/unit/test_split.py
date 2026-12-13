"""Tests for the split module (src/wlm/training/split.py).

These tests only need numpy/pandas — no ML libraries required.
"""

from __future__ import annotations

import pandas as pd

from wlm.training.split import WARMUP_DAYS, SplitBoundaries, apply_split, load_split_boundaries

# ---------------------------------------------------------------------------
# load_split_boundaries — reads params.yaml and derives timestamps
# ---------------------------------------------------------------------------


class TestLoadSplitBoundaries:
    def test_loads_without_error(self):
        b = load_split_boundaries("params.yaml")
        assert isinstance(b, SplitBoundaries)

    def test_start_matches_generator_start_time(self):
        b = load_split_boundaries("params.yaml")
        assert b.start == pd.Timestamp("2026-07-01T00:00:00Z")

    def test_train_start_is_warmup_days_after_start(self):
        b = load_split_boundaries("params.yaml")
        expected = b.start + pd.Timedelta(days=WARMUP_DAYS)
        assert b.train_start == expected

    def test_val_start_is_60_days_after_dataset_start(self):
        """params.yaml split.days = [60, 15, 15]"""
        b = load_split_boundaries("params.yaml")
        assert b.val_start == b.start + pd.Timedelta(days=60)

    def test_test_start_is_15_days_after_val_start(self):
        b = load_split_boundaries("params.yaml")
        assert b.test_start == b.val_start + pd.Timedelta(days=15)

    def test_end_is_15_days_after_test_start(self):
        b = load_split_boundaries("params.yaml")
        assert b.end == b.test_start + pd.Timedelta(days=15)

    def test_boundaries_are_monotonically_increasing(self):
        b = load_split_boundaries("params.yaml")
        assert b.start < b.train_start < b.val_start < b.test_start < b.end

    def test_total_span_is_90_days_including_warmup(self):
        b = load_split_boundaries("params.yaml")
        total = (b.end - b.start).days
        assert total == 90
        assert b.val_start == pd.Timestamp("2026-08-30T00:00Z")
        assert b.test_start == pd.Timestamp("2026-09-14T00:00Z")
        assert b.end == pd.Timestamp("2026-09-29T00:00Z")


# ---------------------------------------------------------------------------
# apply_split — chronological partitioning
# ---------------------------------------------------------------------------


class TestApplySplit:
    def _make_features(self, start: str = "2026-07-01", n: int = 2000) -> pd.DataFrame:
        """Minimal feature-like DataFrame spanning the full 90 days."""
        import numpy as np

        time = pd.date_range(start, periods=n, freq="15min", tz="UTC")
        level = 80 - (np.arange(n) % 500) * 0.05
        return pd.DataFrame(
            {
                "time": time,
                "level": level,
                "target_level_6h": level - 1.0,
                "target_level_24h": level - 2.0,
            }
        )

    def test_no_overlap_between_splits(self):
        features = self._make_features(n=8800)
        b = load_split_boundaries("params.yaml")
        train, val, test = apply_split(features, b, horizon_col="target_level_6h")

        train_times = set(train["time"].astype(str))
        val_times = set(val["time"].astype(str))
        test_times = set(test["time"].astype(str))

        assert train_times.isdisjoint(val_times)
        assert train_times.isdisjoint(test_times)
        assert val_times.isdisjoint(test_times)

    def test_chronological_order_preserved(self):
        features = self._make_features(n=8800)
        b = load_split_boundaries("params.yaml")
        train, val, test = apply_split(features, b, horizon_col="target_level_6h")

        assert train["time"].is_monotonic_increasing
        assert val["time"].is_monotonic_increasing
        assert test["time"].is_monotonic_increasing

        # Train ends before validation starts
        assert train["time"].max() < val["time"].min()
        assert val["time"].max() < test["time"].min()

    def test_train_is_largest_split(self):
        features = self._make_features(n=8800)
        b = load_split_boundaries("params.yaml")
        train, val, test = apply_split(features, b, horizon_col="target_level_6h")
        assert len(train) > len(val)
        assert len(train) > len(test)

    def test_rows_with_nan_target_are_dropped(self):
        import numpy as np

        features = self._make_features(n=8800)
        # Inject NaNs into target for validation rows
        b = load_split_boundaries("params.yaml")
        in_val = features["time"].ge(b.val_start) & features["time"].lt(b.test_start)
        features.loc[in_val & (features.index % 3 == 0), "target_level_6h"] = np.nan

        _, val, _ = apply_split(features, b, horizon_col="target_level_6h")
        assert not val["target_level_6h"].isna().any()

    def test_warmup_rows_excluded_from_all_splits(self):
        """Rows before train_start (the warm-up) must not appear in any split."""
        features = self._make_features(n=8800)
        b = load_split_boundaries("params.yaml")
        train, val, test = apply_split(features, b, horizon_col="target_level_6h")

        for split_df, name in [(train, "train"), (val, "val"), (test, "test")]:
            warmup_rows = split_df["time"].lt(b.train_start)
            assert not warmup_rows.any(), f"Warmup rows found in {name}"
