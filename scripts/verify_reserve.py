"""Independent checks of saved reserve sensitivity results."""

import json
from pathlib import Path

import pandas as pd
import study_reserve as study


def verify():
    d = json.loads((study.OUT / "results.json").read_text())
    assert d["script"] == study.ref.digest(Path(study.__file__))
    assert len(d["runs"]) == 64
    assert len({(r["seed"], r["outage"]) for r in d["runs"]}) == 64
    for row in d["runs"]:
        for p in row["policies"].values():
            assert p["runtime_min"] >= p["starts"] >= 0
            assert p["pumped_l"] <= 40 * p["runtime_min"] + 1e-6
            assert 0 <= p["min_level"] <= 100
            for stamp, hours in zip(p["crossings"], p["hours_after_onset"], strict=True):
                assert (
                    pd.Timestamp(stamp) - pd.Timestamp(row["onset"])
                ).total_seconds() / 3600 == hours
    for factor in (1, 2.5):
        for outage in (False, True):
            rows = [r for r in d["runs"] if r["factor"] == factor and r["outage"] == outage]
            assert len(rows) == 16
            assert study.summarize(rows) == d["summary"][f"{factor}_{outage}"]
    print("64 paired scenarios, 256 trajectories, summaries and crossing times verified")


if __name__ == "__main__":
    verify()
