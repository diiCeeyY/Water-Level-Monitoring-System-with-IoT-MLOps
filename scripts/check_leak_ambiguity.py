"""Pair physically identical losses with two different cause labels."""

import hashlib
import json

import pandas as pd
import yaml
from study_leak_timing import OUT, ROOT

from wlm.data.generator import generate_dataset_with_water_balance
from wlm.tank import load_tank_config


def paired(seed, rate):
    cfg = yaml.safe_load((ROOT / "params.yaml").read_text())["generator"]
    tank = load_tank_config(ROOT / "config/tank.yaml")
    results = []
    for cause, field in [("leak_burst", "flow_lph"), ("consumption_surge", "extra_flow_lph")]:
        spec = dict(cfg["event_catalogue"][cause], duration_hours=[3, 3], split_counts=[0, 1, 0])
        spec[field] = [rate, rate]
        params = dict(
            cfg,
            days=5,
            start_time="2028-09-01T00:00:00Z",
            seed=seed,
            event_catalogue={cause: spec},
            split={"names": ["before", "check", "after"], "days": [1, 3, 1]},
        )
        raw, events, balance = generate_dataset_with_water_balance(params, tank)
        results.append((raw, events, balance))
    (a, x, u), (b, y, v) = results
    assert x.event_type.iloc[0] != y.event_type.iloc[0]
    pd.testing.assert_frame_equal(x[["start_time", "end_time"]], y[["start_time", "end_time"]])
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert abs(u.leak_l.sum() - 3 * rate) < 1e-6 and v.leak_l.sum() == 0
    assert abs(v.consumption_l.sum() - u.consumption_l.sum() - 3 * rate) < 1e-6
    return dict(
        seed=seed,
        flow_lph=rate,
        volume_l=3 * rate,
        start=x.start_time.iloc[0],
        rows=len(a),
        telemetry_equal=True,
        columns=list(a),
        sha256=hashlib.sha256(a.to_csv(index=False, lineterminator="\n").encode()).hexdigest(),
    )


if __name__ == "__main__":
    pairs = [paired(815000 + i, rate) for i, rate in enumerate([90, 120, 140])]
    (OUT / "matched_causes.json").write_text(json.dumps(pairs, indent=2) + "\n")
    print([p["rows"] for p in pairs])
