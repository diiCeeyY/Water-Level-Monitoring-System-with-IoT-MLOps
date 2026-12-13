"""Audit saved development decisions, false alarms and observability at deadline."""

import json

import pandas as pd
import study_demand_twins as study


def audit():
    out = study.OUT
    freeze = json.loads((out / "freeze.json").read_text())
    for name, expected in freeze["hashes"].items():
        assert study.ref.digest(study.ref.ROOT / name) == expected
    selected = str(freeze["selected"])
    stages = {}
    prior = set()
    for stage, (_, start, count, _) in study.STAGES.items():
        report = json.loads((out / f"{stage}.json").read_text())
        rows = report["runs"]
        seeds = [r["seed"] for r in rows]
        assert seeds == list(range(start, start + count))
        assert not prior.intersection(seeds)
        prior.update(seeds)
        if stage == "calibration":
            assert study.choose(report["summary"]) == freeze["selected"]
        for key, summary in report["summary"].items():
            assert study.summarize(rows, key) == summary
        pairs = []
        for row in rows:
            start_at = pd.Timestamp(row["onset"])
            change = row["first_inflow_difference"]
            change = pd.Timestamp(change) if change else None
            for policy in row["policies"].values():
                healthy = list(map(pd.Timestamp, policy["healthy"]))
                times = list(map(pd.Timestamp, policy["outage"]))
                assert (
                    policy["false"]
                    == study.ref.alert_metrics([dict(time=x) for x in healthy], [])[1]
                )
                if change is not None:
                    assert [x for x in times if x <= change] == [x for x in healthy if x <= change]
                for stamp, lead in zip(row["targets"], policy["leads"], strict=True):
                    t = pd.Timestamp(stamp)
                    eligible = [x for x in times if start_at <= x <= t and t - x <= 48 * study.H]
                    assert lead == ((t - min(eligible)).total_seconds() / 60 if eligible else None)
            for i, stamp in enumerate(row["targets"]):
                deadline = pd.Timestamp(stamp) - 6 * study.H
                assert change is not None
                pairs.append(
                    dict(
                        seed=row["seed"],
                        deadline=deadline.isoformat(),
                        deadline_before_or_at_first_inflow_difference=bool(deadline <= change),
                        available_minutes=(deadline - change).total_seconds() / 60,
                        conditional=row["policies"]["conditional"]["leads"][i],
                        selected=row["policies"][selected]["leads"][i],
                    )
                )
        stages[stage] = pairs
        print(
            stage,
            "indistinguishable",
            sum(p["available_minutes"] <= 0 for p in pairs),
            "late or absent",
            [
                (p["seed"], p["available_minutes"], p["conditional"], p["selected"])
                for p in pairs
                if (p["selected"] or 0) < 360
            ],
        )
    study.ref.json_write(out / "deadlines.json", stages)


def verify_indicator():
    import study_supply_indicator as indicator

    d = json.loads((study.OUT / "hypothetical.json").read_text())
    assert d["script"] == study.ref.digest(study.ref.ROOT / "scripts/study_supply_indicator.py")
    assert d["parent"] == study.ref.digest(study.ref.ROOT / "scripts/study_demand_twins.py")
    assert set(d["stages"]) == set(indicator.STAGES)
    for stage, result in d["stages"].items():
        seed, _, duration = indicator.STAGES[stage]
        rows = result["runs"]
        assert [r["seed"] for r in rows] == list(range(seed, seed + indicator.N))
        assert indicator.summarize(rows) == result["summary"]
        for row in rows:
            onset = pd.Timestamp(row["onset"])
            end = pd.Timestamp(row["end"])
            assert end - onset == duration * study.H
            assert all(onset < pd.Timestamp(t) < end for t in row["switch"]["decisions"])
            assert row["combined"]["decisions"] == sorted(
                row["switch"]["decisions"] + row["base"]["decisions"]
            )
            for key in ("base", "switch", "combined"):
                times = list(map(pd.Timestamp, row[key]["decisions"]))
                for stamp, lead in zip(row["targets"], row[key]["leads"], strict=True):
                    t = pd.Timestamp(stamp)
                    eligible = [x for x in times if onset <= x <= t and t - x <= 48 * study.H]
                    assert lead == ((t - min(eligible)).total_seconds() / 60 if eligible else None)


if __name__ == "__main__":
    audit()
    verify_indicator()
