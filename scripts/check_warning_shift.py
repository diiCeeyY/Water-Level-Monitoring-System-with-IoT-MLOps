"""Additional development stress test for cold start after demand jumps tenfold."""

import json
from dataclasses import replace

import joblib
import pandas as pd
from study_warning_history import (
    FEATURES,
    MODEL_PATH,
    OUT,
    PROFILE_DIR,
    ROOT,
    AnomalyBundle,
    build_issue_features,
    evaluate_run,
    find_critical_crossings,
    generation_params,
    hashes,
    json_write,
    load_tank_config,
    quality_mask,
)

from wlm.data.generator import generate_dataset_with_water_balance


def run():
    frozen = json.loads((OUT / "protocol.json").read_text())
    assert hashes() == frozen["hashes"]
    model = joblib.load(MODEL_PATH)
    profile = AnomalyBundle.load(PROFILE_DIR).profile
    tank = replace(load_tank_config(ROOT / "config/tank.yaml"), nominal_flow_lpm=3)
    date = pd.Timestamp("2029-07-01", tz="UTC")
    start = date + pd.Timedelta(days=9)
    rows = []
    for seed in range(823000, 823004):
        cfg = generation_params(seed, 39, [9, 28, 2])
        cfg["start_time"] = date.isoformat()
        _, _, normal = generate_dataset_with_water_balance(cfg, tank)
        high = dict(cfg, daily_consumption_multiplier=10)
        _, _, heavy = generate_dataset_with_water_balance(high, tank)
        demand = normal.consumption_l.to_numpy().copy()
        split = 9 * 1440
        demand[split:] = heavy.consumption_l.to_numpy()[split:]
        raw, _, balance = generate_dataset_with_water_balance(
            cfg, tank, consumption_override=demand
        )
        assert (balance.consumption_l.to_numpy() == demand).all()
        raw["ts"] = pd.to_datetime(raw.ts, utc=True)
        f, diag = build_issue_features(raw, profile=profile)
        frame = pd.DataFrame(
            dict(
                time=f.time,
                level=f.level,
                eligible=quality_mask(f, diag),
                score=model.predict_proba(f[FEATURES])[:, 1],
                pump=f.pump_frac_now,
            )
        )
        crossings = find_critical_crossings(raw)
        meta = dict(
            seed=seed, scenario="abrupt_shift", crossings=[t.isoformat() for t in crossings]
        )
        for path, choice in [("baseline", None), ("combined", frozen["choice"])]:
            result = evaluate_run(frame, meta, start, choice)
            rows.append(dict(path=path, **result))
            print(
                seed,
                path,
                result["timely"],
                result["crossings"],
                result["matches"][0]["lead_hours"],
                flush=True,
            )
    json_write(
        OUT / "shift.json",
        dict(shift_at=start.isoformat(), choice=frozen["choice"], hashes=hashes(), runs=rows),
    )


if __name__ == "__main__":
    run()
