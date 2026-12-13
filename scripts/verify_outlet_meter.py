"""Reconcile reported counts and inspect the frozen outlet detector's late decisions."""

import argparse
import json
from pathlib import Path

import pandas as pd
from study_outlet_meter import OUT, STAGES, base, detect, digest, json_write, tank


def audit(cache):
    protocol = OUT / "protocol.json"
    p = json.loads(protocol.read_text())
    assert p["hashes"]["script"] == digest(Path(__file__).with_name("study_outlet_meter.py"))
    assert p["hashes"]["baseline"] == digest(tank.OUT / "protocol.json")
    assert tank.fingerprints() == json.loads((tank.OUT / "protocol.json").read_text())["hashes"]
    late = []
    for stage in STAGES:
        result = json.loads((OUT / f"{stage}.json").read_text())
        assert result["protocol_hash"] == digest(protocol)
        for arm, r in result["results"].items():
            stats = r["summary"]
            assert len(r["controls"]) * 4 == stats["control_weeks"]
            for field, rate in [("flags", "flag_rate"), ("confirmations", "confirmation_rate")]:
                assert sum(c[field] for c in r["controls"]) / stats["control_weeks"] == stats[rate]
            for kind in {e["kind"] for e in r["events"]}:
                rows = [e for e in r["events"] if e["kind"] == kind]
                assert len(rows) == stats[kind]["events"]
                for key in ("flag", "confirmation"):
                    delays = [e[key] for e in rows if e[key] is not None]
                    assert len(delays) == stats[kind][key]
                    if kind in base.LIMITS:
                        n = sum(d <= base.LIMITS[kind] for d in delays)
                        assert n == stats[kind][key + "_timely"]
            if stage == "stress":
                print(arm, stats)
        if stage != "evaluation":
            continue
        for e in result["results"]["outlet"]["events"]:
            limit = base.LIMITS.get(e["kind"])
            if limit is None or (e["confirmation"] is not None and e["confirmation"] <= limit):
                continue
            f = pd.read_parquet(cache / f"{e['seed']}.parquet")
            start = pd.Timestamp(e["start"])
            x = f.loc[f.time.between(start, start + pd.Timedelta(minutes=limit))].copy()
            x["vote"] = detect(x, "outlet", **p["choice"])
            trace = x[["time", "current", "outlet_fast", "outlet_slow", "vote"]]
            late.append(
                dict(
                    **e,
                    deadline_min=limit,
                    trace=json.loads(trace.to_json(orient="records", date_format="iso")),
                )
            )
    json_write(OUT / "late.json", dict(protocol_hash=digest(protocol), late=late))
    print("Reconciled all reports. Late events:", len(late))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    audit(parser.parse_args().cache)
