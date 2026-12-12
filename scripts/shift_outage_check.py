"""Separate outage stress test on the same 3 L/min tank as the shift study."""

import json
from dataclasses import replace

import joblib
import pandas as pd
from prepare_shift_windows import (
    DEST,
    MODEL_PATH,
    PROFILE_DIR,
    ROOT,
    AnomalyBundle,
    generation_params,
    inputs,
    json_write,
    load_tank_config,
)
from study_shift_deadlines import acceleration, evaluate, fingerprint

from wlm.data.generator import generate_dataset


def run():
    protocol = json.loads((DEST / "protocol.json").read_text())
    assert fingerprint() == protocol["hashes"]
    tank = replace(load_tank_config(ROOT / "config/tank.yaml"), nominal_flow_lpm=3)
    model = joblib.load(MODEL_PATH)
    profile = AnomalyBundle.load(PROFILE_DIR).profile
    start = pd.Timestamp("2030-07-01", tz="UTC")
    output = []
    for seed in range(833000, 833008):
        cfg = generation_params(seed, 15, [9, 4, 2])
        cfg.update(
            start_time=start.isoformat(),
            event_catalogue={
                "supply_outage": dict(
                    event_type="supply_outage", split_counts=[0, 1, 0], duration_hours=[50, 50]
                )
            },
        )
        raw, events = generate_dataset(cfg, tank)
        raw["ts"] = pd.to_datetime(raw.ts, utc=True)
        frame, crossings = inputs(raw, profile, model)
        steps = protocol["choice"]["steps"]
        frame[str(steps)] = acceleration(frame, steps)
        onset = events.start_time.iloc[0]
        meta = dict(
            seed=seed,
            scenario="outage",
            shift=onset,
            divergence=onset,
            crossings=[t.isoformat() for t in crossings],
        )
        for path, choice in [("baseline", None), ("candidate", protocol["choice"])]:
            # For outages the extra metric measures time since onset only.
            row = evaluate(frame, meta, start + pd.Timedelta(days=7), choice)
            for m in row["matches"]:
                m["timely_after_onset"] = m.pop("timely_after_divergence")
            row.pop("divergence")
            output.append(dict(path=path, **row))
        print(seed, flush=True)
    json_write(
        DEST / "outage.json", dict(choice=protocol["choice"], hashes=fingerprint(), runs=output)
    )


if __name__ == "__main__":
    run()
