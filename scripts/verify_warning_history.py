"""Reconcile event records and stricter per-crossing warning windows."""

import json

import pandas as pd
from study_warning_history import HOUR, OUT, hashes, json_write


def audit(run):
    crossings = [pd.Timestamp(m["crossing_time"]) for m in run["matches"]]
    alerts = [pd.Timestamp(d["time"]) for d in run["decisions"]]
    assert alerts == sorted(set(alerts))
    assert all(y - x >= 6 * HOUR for x, y in zip(alerts, alerts[1:], strict=False))
    assert len(crossings) == run["crossings"] == run["timely"] + run["late"] + run["missed"]
    assert run["alerts"] == sum(d["in_window"] for d in run["decisions"])
    matched = [any(6 * HOUR <= c - a <= 48 * HOUR for a in alerts) for c in crossings]
    assert sum(matched) == run["timely"]
    assert matched == [m["meets_6h"] for m in run["matches"]]
    result = {}
    for hours in [12, 24, 48]:
        remaining = list(crossings)
        count = 0
        for t in alerts:
            feasible = [c for c in remaining if 6 * HOUR <= c - t <= hours * HOUR]
            if feasible:
                count += 1
                remaining.remove(min(feasible))
        result[str(hours)] = count
    assert result["24"] == run["distinct_6_24"]
    return result


def verify():
    protocol = json.loads((OUT / "protocol.json").read_text())
    assert protocol["hashes"] == hashes()
    results = {}
    for stage in ["calibrate", "evaluate", "shift"]:
        data = json.loads((OUT / f"{stage}.json").read_text())
        assert data["choice"] == protocol["choice"] and data["hashes"] == protocol["hashes"]
        for path in ["baseline", "combined"]:
            runs = (
                [r for r in data["runs"] if r["path"] == path]
                if stage == "shift"
                else data[path]["runs"]
            )
            for name in sorted({r["scenario"] for r in runs}):
                group = [r for r in runs if r["scenario"] == name]
                counts = [audit(r) for r in group]
                sums = {
                    k: sum(r[k] for r in group)
                    for k in [
                        "crossings",
                        "timely",
                        "missed",
                        "late",
                        "alerts",
                        "false_episodes",
                        "no_next_24h",
                    ]
                }
                if stage != "shift":
                    assert all(data[path]["summary"][name][k] == v for k, v in sums.items())
                sums["distinct"] = {k: sum(r[k] for r in counts) for k in ("12", "24", "48")}
                results[f"{stage}/{path}/{name}"] = sums
    json_write(OUT / "audit.json", results)


if __name__ == "__main__":
    verify()
