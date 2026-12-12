"""Repeat the frozen detector on independent seeds and audit first deadlines."""

import argparse
import json
from pathlib import Path

import study_draw_frequency as study

REPLICATION = ("2034-07-01", 873000, 16)


study.STAGES["replicate"] = REPLICATION


def repeat(cache):
    protocol = json.loads((study.OUT / "protocol.json").read_text())
    assert protocol["hashes"] == study.fingerprint()

    study.windows.STAGES.update(study.STAGES)
    study.prepare("replicate", cache)
    runs = list(study.load("replicate", cache))
    for frame, _, _ in runs:
        frame["draw_score"] = study.draw_score(frame)
    paths = {
        "previous_combined": study.score(runs, None),
        "confirmation_only": study.score(list(study.candidate(runs, None)), None),
        "frequency": study.score(list(study.candidate(runs, protocol["limit"])), None),
    }
    study.windows.json_write(study.OUT / "replicate.json", dict(stage=REPLICATION, paths=paths))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    repeat(args.cache)
