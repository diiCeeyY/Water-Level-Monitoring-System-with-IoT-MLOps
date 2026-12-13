"""Recompute paired timing from saved decisions and crossings."""

import json
from datetime import datetime
from pathlib import Path
from statistics import median

import study_pump_cadence as study


def lead(row, key, match):
    crossing = datetime.fromisoformat(match["crossing_time"])
    onset = datetime.fromisoformat(row["onset"])
    issues = [datetime.fromisoformat(t) for t in row[key]["decisions"]]
    minutes = [(crossing - t).total_seconds() / 60 for t in issues if onset <= t <= crossing]
    best = max((x for x in minutes if x <= 48 * 60), default=None)
    assert match["timely_after_onset"] == (best is not None and best >= 360)
    return best


def verify(stage):
    d = json.loads((study.OUT / f"{stage}.json").read_text())
    assert d["script"] == study.digest(Path(study.__file__))
    assert d["parent"] == study.digest(Path(study.reference.__file__))
    outages = [r for r in d["runs"] if r["outage"]]
    controls = [r for r in d["runs"] if not r["outage"]]
    assert len(outages) == len(controls) == study.STAGES[stage][2]
    pairs = []
    for r in outages:
        for a, b in zip(r["15"]["matches"], r["5"]["matches"], strict=True):
            assert a["crossing_time"] == b["crossing_time"]
            pairs.append(
                dict(
                    seed=r["seed"],
                    crossing=a["crossing_time"],
                    slow=lead(r, "15", a),
                    fast=lead(r, "5", b),
                )
            )
    for key, name in [("15", "slow"), ("5", "fast")]:
        s = d["summary"][key]
        assert len(pairs) == s["crossings"]
        assert sum((p[name] or 0) >= 360 for p in pairs) == s["after_onset"]
        assert sum(r[key]["false"] for r in controls) == s["false"]
    changes = [p["fast"] - p["slow"] for p in pairs if None not in (p["fast"], p["slow"])]
    result = dict(
        pairs=pairs,
        median_change_min=median(changes) if changes else None,
        outage_false={key: sum(r[key]["false"] for r in outages) for key in ["15", "5"]},
        no_crossing=[r["seed"] for r in outages if not r["5"]["matches"]],
    )
    print(stage, result["outage_false"], result["no_crossing"], changes)
    return result


if __name__ == "__main__":
    study.json_write(study.OUT / "paired.json", {stage: verify(stage) for stage in study.STAGES})
