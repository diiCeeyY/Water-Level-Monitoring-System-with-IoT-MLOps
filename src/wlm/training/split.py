"""Chronological train/validation/test splitter for the 90-day dataset.

Reads params.yaml ``split`` section and returns the boundary timestamps so
every part of the pipeline uses the same, deterministic cuts.

Split definition (PROJECT_GUIDE §12.3):
  Warm-up  : days 1-7   (needed for 7-day lag, excluded from targets)
  Train    : days 8-60   (53 usable days)
  Validation: days 61-75 (15 days)
  Test     : days 76-90 (15 days)

The generator starts at ``generator.start_time``; we derive boundaries from
that plus the cumulative day counts in ``params.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd
import yaml

# Warm-up days needed to fill the longest lag (7-day = 672 steps)
WARMUP_DAYS: Final[int] = 7


@dataclass(frozen=True)
class SplitBoundaries:
    """UTC timestamps marking each split boundary (inclusive left edges)."""

    start: pd.Timestamp  # first row of the dataset
    train_start: pd.Timestamp  # first usable training target
    val_start: pd.Timestamp  # first validation row
    test_start: pd.Timestamp  # first test row
    end: pd.Timestamp  # one step past the last row


def load_split_boundaries(params_path: str | Path = "params.yaml") -> SplitBoundaries:
    """Parse params.yaml and return the four boundary timestamps."""
    params = yaml.safe_load(Path(params_path).read_text())

    gen = params["generator"]
    start = pd.to_datetime(gen["start_time"], utc=True)

    split_days: list[int] = params["split"]["days"]
    if len(split_days) != 3 or min(split_days) <= 0 or split_days[0] <= WARMUP_DAYS:
        raise ValueError("Expected three positive splits with training time after warm-up.")
    if sum(split_days) != gen["days"]:
        raise ValueError("split.days must sum to generator.days, including warm-up.")

    warmup_end = start + pd.Timedelta(days=WARMUP_DAYS)
    train_start = warmup_end
    val_start = start + pd.Timedelta(days=split_days[0])
    test_start = val_start + pd.Timedelta(days=split_days[1])
    dataset_end = test_start + pd.Timedelta(days=split_days[2])

    return SplitBoundaries(
        start=start,
        train_start=train_start,
        val_start=val_start,
        test_start=test_start,
        end=dataset_end,
    )


def apply_split(
    features: pd.DataFrame,
    boundaries: SplitBoundaries,
    *,
    horizon_col: str,
    time_col: str = "time",
    horizon_steps: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a feature DataFrame into (train, val, test) using boundaries.

    Rows without valid targets are dropped *after* splitting. Set
    ``horizon_steps`` to purge samples whose future targets cross a split edge.

    Parameters
    ----------
    features:    Full feature DataFrame from build_forecasting_features().
    boundaries:  Output of load_split_boundaries().
    horizon_col: Target column to check for NaN (e.g. 'target_level_6h').
    time_col:    Column holding the grid timestamp.
    horizon_steps: Purge this many 15-minute rows from each split end so
        future targets cannot cross into the next split.

    Returns
    -------
    (train, val, test) DataFrames, each with valid targets only.
    """
    if horizon_steps < 0:
        raise ValueError("horizon_steps must be non-negative.")

    embargo = pd.Timedelta(minutes=15 * horizon_steps)
    t = features[time_col]

    train = features.loc[t.ge(boundaries.train_start) & t.lt(boundaries.val_start - embargo)].copy()
    val = features.loc[t.ge(boundaries.val_start) & t.lt(boundaries.test_start - embargo)].copy()
    test = features.loc[t.ge(boundaries.test_start) & t.lt(boundaries.end - embargo)].copy()

    # Drop rows where the target is NaN (last h steps of each split)
    train = train.dropna(subset=[horizon_col])
    val = val.dropna(subset=[horizon_col])
    test = test.dropna(subset=[horizon_col])

    return train, val, test
