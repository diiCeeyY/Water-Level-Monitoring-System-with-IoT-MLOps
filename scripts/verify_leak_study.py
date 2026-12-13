"""Check the frozen experiment artifacts and recompute timing summaries."""

import json

from study_leak_timing import LIMITS, OUT, STAGES, digest, hashes


def verify():
    protocol = OUT / "protocol.json"
    frozen = json.loads(protocol.read_text())
    assert hashes() == frozen["hashes"]
    for stage in ["calibrate", "evaluate", "stress"]:
        result = json.loads((OUT / f"{stage}.json").read_text())
        assert result["protocol_sha256"] == digest(protocol)
        assert result["thresholds"] == frozen["thresholds"]
        _, first, n, c = STAGES[stage]
        reference = None
        for variant, stats in result["summary"].items():
            controls = [item for item in result["controls"] if item["variant"] == variant]
            assert len(controls) == c and stats["control_weeks"] == 4 * c
            assert {r["seed"] for r in controls} == set(range(first + n, first + n + c))
            for field in ["episodes", "confirmed", "positive_grids", "additional"]:
                assert stats[field] == sum(r[field] for r in controls)
            events = [item for item in result["events"] if item["variant"] == variant]
            keys = {(e["seed"], e["kind"], e["start"], e["end"]) for e in events}
            assert {r["seed"] for r in events} == set(range(first, first + n))
            assert len(keys) == len(events)
            if reference is not None:
                assert reference == keys
            reference = keys
            for kind in {e["kind"] for e in events}:
                rows = [e for e in events if e["kind"] == kind]
                assert stats[kind]["n"] == len(rows)
                for e in rows:
                    if e["confirmed_delay"] is not None:
                        assert e["delay"] is not None and e["confirmed_delay"] >= e["delay"] + 15
                for field, count in [("delay", "flagged"), ("confirmed_delay", "confirmed")]:
                    delays = [e[field] for e in rows if e[field] is not None]
                    assert stats[kind][count] == len(delays)
                    if kind in LIMITS:
                        assert stats[kind][field + "_timely"] == sum(
                            0 <= d <= LIMITS[kind] for d in delays
                        )
        print(stage, "verified")


if __name__ == "__main__":
    verify()
