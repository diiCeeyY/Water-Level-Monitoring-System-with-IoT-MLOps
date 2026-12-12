"""Build independent normal-operation sequences for a 24-hour level ablation."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_crossing_risk_followup import ROOT, generation_params, sha256_file

from wlm.data.generator import generate_dataset
from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
from wlm.models.bundle import ForecastBundle
from wlm.tank import load_tank_config

BUNDLE = ROOT / "models/serving_cache/wlm-forecast-24h"
OUT = ROOT / "reports/success/level_ablation"
STAGES = {
    "fit": ("2031-01-01", 841000, 10),
    "selection": ("2031-04-01", 842000, 4),
    "calibration": ("2031-07-01", 843000, 4),
    "evaluation": ("2031-10-01", 844000, 6),
}
MODEL_HASH = "d32e40694fda215bc281765ecbfcd5e68f557924834dd68a07e4dccbb2d5c5a0"


def load_bundle():
    if sha256_file(BUNDLE / "model.joblib") != MODEL_HASH:
        raise ValueError("reference model mismatch")
    bundle = ForecastBundle.load(BUNDLE)
    assert len(bundle.feature_cols) == 51 and "level" not in bundle.feature_cols
    return bundle


def align(grid, bundle, start):
    f = build_forecasting_features(grid, profile=bundle.profile)
    assert f.time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    # Match the future target by timestamp independently of the shifted label.
    actual = grid.set_index("time").level.reindex(f.time + pd.Timedelta(hours=24)).to_numpy()
    np.testing.assert_allclose(
        actual, f.target_level_24h.to_numpy(), equal_nan=True, rtol=0, atol=0
    )
    f["incumbent"] = bundle.predict(f[bundle.feature_cols])
    first = start + pd.Timedelta(days=7)
    f = f[f.time.between(first, first + pd.Timedelta(days=21), inclusive="left")].copy()
    assert len(f) == 3 * 672
    f["week"] = ((f.time - first) // pd.Timedelta(days=7)) + 1
    keep = f[["level", "target_level_24h", "incumbent"]].notna().all(axis=1)
    return f.loc[
        keep, ["time", "week", "level", "target_level_24h", "incumbent", *bundle.feature_cols]
    ]


def prepare(stage, cache, indices):
    cache.mkdir(exist_ok=True, parents=True)
    bundle = load_bundle()
    tank = load_tank_config(ROOT / "config/tank.yaml")
    stamp, first, n = STAGES[stage]
    start = pd.Timestamp(stamp, tz="UTC")
    for i in indices:
        assert 0 <= i < n
        seed = first + i
        cfg = generation_params(seed, 30, [7, 21, 2])
        cfg["start_time"] = start.isoformat()
        raw, events = generate_dataset(cfg, tank)
        assert events.empty
        frame = align(resample_to_grid(raw), bundle, start)
        frame["seed"] = seed
        frame.to_parquet(cache / f"{seed}.parquet", index=False)
        print(seed, len(frame), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.stage, args.cache, range(STAGES[args.stage][2]))
