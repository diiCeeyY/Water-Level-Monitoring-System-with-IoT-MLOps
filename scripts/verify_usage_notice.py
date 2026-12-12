"""Verify paired predictions and isolate the effective notice scenarios."""

import json
from collections import Counter
from datetime import datetime, timedelta

from study_level_ablation import digest, json_write
from study_usage_notice import OUT, STAGES, prior


def verify(stage):
    path = OUT / f"{stage}.json"
    raw = json.loads(path.read_text())
    assert raw["protocol"] == digest(OUT / "protocol.json")
    data = raw["results"]
    assert data["none"] == data["cancelled"]
    assert json.loads((prior.OUT / "protocol.json").read_text())["hashes"] == prior.fingerprint()
    _, first, n = STAGES[stage]
    modes = Counter()
    failures = []
    detail = []
    for key, case in data.items():
        controls = {r["seed"]: r for r in case["runs"] if r["scenario"] == "ordinary"}
        assert len(controls) == n and not any(c["crossings"] for c in controls.values())
        assert case["summary"]["false"] == sum(c["false_episodes"] for c in controls.values())
        count = 0
        for r in case["runs"]:
            if r["scenario"] == "ordinary":
                continue
            c = controls[r["seed"]]
            assert r["plan"] == c["plan"]
            if key == "early":
                assert c["extra_votes"] == r["extra_votes"]
                assert c["trigger_times"] == r["trigger_times"]
            i = r["seed"] - first
            mode = ("early", "early", "late", "none")[(i + i // 4) % 4]
            alerts = [datetime.fromisoformat(t) for t in r["alerts"]]
            for j, m in enumerate(r["matches"]):
                t = datetime.fromisoformat(m["crossing_time"])
                timely = any(timedelta(hours=6) <= t - a <= timedelta(hours=48) for a in alerts)
                assert m["meets_6h"] == timely
                count += timely
                if key == "mixed" and j == 0:
                    modes[mode] += 1
                    modes[mode + "_timely"] += timely
                    detail.append(
                        dict(
                            seed=r["seed"],
                            notice=mode,
                            issue=r["trigger_times"],
                            timely=timely,
                            lead=m["lead_hours"],
                        )
                    )
                if key == "mixed" and not timely:
                    failures.append(dict(seed=r["seed"], index=j + 1, mode=mode, **m))
        assert count == case["summary"]["timely"]
    print(stage, dict(modes))
    for key in ("none", "early", "late", "mixed"):
        print(key, data[key]["summary"])
    return dict(hash=digest(path), first=dict(modes), detail=detail, failures=failures)


if __name__ == "__main__":
    json_write(OUT / "audit.json", {k: verify(k) for k in ("evaluation", "replication")})
