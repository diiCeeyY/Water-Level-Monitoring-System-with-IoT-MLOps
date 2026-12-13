"""Verify saved decisions and independently audit six-hour deadlines."""

import json

import pandas as pd
import study_restoration as study

H = study.H
OUT = study.OUT


def audit():
    frozen = json.loads((OUT / "freeze.json").read_text())
    assert frozen["hashes"] == study.hashes()
    seen = set()
    result = {}
    for stage, (date, first, n) in study.STAGES.items():
        report = json.loads((OUT / f"{stage}.json").read_text())
        rows = report["runs"]
        assert {r["seed"] for r in rows} == set(range(first, first + 6 * n))
        assert len(rows) == 6 * n
        if stage == "calibration":
            assert {m: study.choose(rows, m) for m in ("wait", "notice")} == frozen["waits"]
        pairs = []
        for row in rows:
            assert row["seed"] not in seen
            seen.add(row["seed"])
            onset, end = map(pd.Timestamp, (row["onset"], row["end"]))
            _, lo, hi = study.JOBS[row["job"]]
            assert lo * H <= end - onset <= hi * H
            targets = [pd.Timestamp(t) for t in row["targets"]]
            assert targets == [
                pd.Timestamp(t) for t in row["crossings"] if onset <= pd.Timestamp(t) < end
            ]
            for key, item in row["policies"].items():
                extra = item.get("extra", [])
                assert item["times"] == sorted(row["policies"]["base"]["times"] + extra)
                assert all(onset <= pd.Timestamp(x) < end for x in extra)
                times = list(map(pd.Timestamp, item["times"]))
                assert all(
                    pd.Timestamp(date, tz="UTC") + 168 * H
                    <= t
                    < pd.Timestamp(date, tz="UTC") + 312 * H
                    for t in times
                )
                for t, lead in zip(targets, item["leads"], strict=True):
                    eligible = [x for x in times if onset <= x <= t and t - x <= 48 * H]
                    assert lead == ((t - min(eligible)).total_seconds() / 60 if eligible else None)
                false = [
                    x
                    for x in times
                    if not any(-12 * H <= pd.Timestamp(t) - x <= 48 * H for t in row["crossings"])
                ]
                assert item["false"] == int(bool(false)) + sum(
                    b - a > 6 * H for a, b in zip(false, false[1:])
                )
            for i, t in enumerate(targets):
                pairs.append(
                    dict(
                        seed=row["seed"],
                        job=row["job"],
                        factor=row["multiplier"],
                        minutes_from_onset_to_deadline=(t - onset - 6 * H).total_seconds() / 60,
                        leads={k: v["leads"][i] for k, v in row["policies"].items()},
                    )
                )
        for group, metrics in report["summary"].items():
            members = [
                r
                for r in rows
                if group in ("all", r["job"], "heavy" if r["multiplier"] > 1 else "ordinary")
            ]
            assert all(study.stats(members, k) == s for k, s in metrics.items())
        result[stage] = pairs
        print(
            stage,
            "crossings",
            len(pairs),
            "deadlines before onset",
            sum(p["minutes_from_onset_to_deadline"] < 0 for p in pairs),
        )
    study.ref.json_write(OUT / "deadlines.json", result)


if __name__ == "__main__":
    audit()
