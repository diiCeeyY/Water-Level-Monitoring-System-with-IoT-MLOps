"""Audit the frozen draw-frequency runs without changing the decision rule."""

import argparse
import json
from pathlib import Path

import pandas as pd
from study_draw_frequency import OUT, windows
from study_warning_history import HOUR, distinct_matches


def audit(stage, cache):
    paths = json.loads((OUT / f"{stage}.json").read_text())["paths"]
    summary = {}
    rows = []
    for name, path in paths.items():
        pairs = 0
        first = 0
        mirrored = 0
        controls = {r["seed"]: r for r in path["runs"] if r["scenario"] == "ordinary"}
        for run in path["runs"]:
            if run["scenario"] != "shift" or not run["matches"]:
                continue
            seed = run["seed"]
            control = controls[seed]
            assert not control["crossings"]
            events = [pd.Timestamp(m["crossing_time"]) for m in run["matches"]]
            alerts = [{"time": pd.Timestamp(t)} for t in run["alerts"]]
            pairs += len(distinct_matches(alerts, events))
            first += int(run["matches"][0]["meets_6h"])
            deadline = events[0] - 6 * HOUR

            def before(record):
                return [
                    t
                    for t in record["alerts"]
                    if events[0] - 48 * HOUR <= pd.Timestamp(t) <= deadline
                ]

            shared = set(before(run)) & set(before(control))
            mirrored += int(bool(shared))
            if name == "frequency":

                def prefix(kind):
                    frame = pd.read_parquet(cache / f"{seed}_{kind}.parquet")
                    return frame.loc[frame.time <= deadline]

                identical = prefix("shift").equals(prefix("ordinary"))
                if identical:
                    assert before(run) == before(control)
                rows.append(
                    dict(
                        seed=seed,
                        deadline=deadline.isoformat(),
                        identical_grid_inputs=identical,
                        first_level_difference=run["divergence"],
                        timely=before(run),
                        same_times_on_control=sorted(shared),
                    )
                )
        summary[name] = {
            **{k: v for k, v in path.items() if k != "runs"},
            "distinct_6_24h": pairs,
            "first_standard": first,
            "first_also_on_control": mirrored,
        }
    identical_count = sum(r["identical_grid_inputs"] for r in rows)
    print(stage, identical_count, summary)
    return dict(summary=summary, identical_count=identical_count, first_deadlines=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    windows.json_write(
        OUT / "audit.json", {s: audit(s, args.cache) for s in ("evaluate", "replicate")}
    )
