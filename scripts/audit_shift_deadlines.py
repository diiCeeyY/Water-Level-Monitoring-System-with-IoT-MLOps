"""Check every paired alert result and isolate the first decision opportunity."""

import argparse
import json
from pathlib import Path

import pandas as pd
from study_shift_deadlines import DEST, HOUR, evaluate, fingerprint, json_write, load


def audit(cache):
    protocol = json.loads((DEST / "protocol.json").read_text())
    assert protocol["hashes"] == fingerprint()
    choice = protocol["choice"]
    table = []
    for stage in ["calibrate", "evaluate"]:
        result = json.loads((DEST / f"{stage}.json").read_text())
        assert result["hashes"] == fingerprint() and result["choice"] == choice
        for idx, (frame, meta, start) in enumerate(load(stage, cache)):
            for path, policy in [("baseline", None), ("candidate", choice)]:
                row = evaluate(frame, meta, start, policy)
                assert row == result[path]["runs"][idx]
            if stage != "evaluate" or meta["scenario"] != "shift":
                continue
            m = row["matches"][0]
            deadline = pd.Timestamp(m["crossing_time"]) - 6 * HOUR
            divergence = pd.Timestamp(meta["divergence"])
            before = frame[frame.time.between(divergence, deadline)]
            good = before[before.eligible & before.level.gt(15)]
            assert bool(len(before)) == m["opportunity"]
            table.append(
                dict(
                    seed=meta["seed"],
                    shift=meta["shift"],
                    crossing=m["crossing_time"],
                    deadline=deadline.isoformat(),
                    divergence=meta["divergence"],
                    issues=len(before),
                    eligible=len(good),
                    max_acceleration=float(good[str(choice["steps"])].max()) if len(good) else None,
                    max_score=float(good.score.max()) if len(good) else None,
                    max_votes=int(good.votes.max()) if len(good) else None,
                    timely_response=m["timely_after_divergence"],
                )
            )
    outage = json.loads((DEST / "outage.json").read_text())
    assert outage["hashes"] == fingerprint() and outage["choice"] == choice
    for r in outage["runs"]:
        for m in r["matches"]:
            t = pd.Timestamp(m["crossing_time"])
            assert m["meets_6h"] == any(
                6 * HOUR <= t - pd.Timestamp(a) <= 48 * HOUR for a in r["alerts"]
            )
    json_write(DEST / "first_deadlines.json", table)
    print(
        [
            (x["seed"], x["eligible"], x["max_acceleration"], x["max_score"])
            for x in table
            if x["issues"]
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    audit(parser.parse_args().cache)
