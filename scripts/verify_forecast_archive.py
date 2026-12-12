"""Read-only verification of archived 24-hour metrics without a local model cache."""

import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/success/level_ablation"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_metrics(rows, metrics):
    for name, expected in metrics.items():
        errors = [float(r[name]) - float(r["target_level_24h"]) for r in rows]
        low = [abs(e) for r, e in zip(rows, errors, strict=True) if float(r["level"]) < 40]
        require(len(rows) == expected["n"] and len(low) == expected["low_count"], name + " counts")
        actual = dict(
            mae=math.fsum(map(abs, errors)) / len(rows),
            bias=math.fsum(errors) / len(rows),
            low_mae=math.fsum(low) / len(low) if low else None,
        )
        for k, v in actual.items():
            if v is None:
                require(expected[k] is None, name + " missing subset")
            else:
                require(math.isclose(v, expected[k], rel_tol=0, abs_tol=1e-9), name + " " + k)


def verify(directory, candidate):
    result = json.loads((directory / "evaluation.json").read_bytes())
    for file, key in [("protocol.json", "protocol_hash"), ("origins.csv.gz", "origins_hash")]:
        data = (directory / file).read_bytes()
        if file.endswith(".json"):
            data = data.replace(b"\r\n", b"\n")
        require(hashlib.sha256(data).hexdigest() == result[key], file + " checksum")
    with gzip.open(directory / "origins.csv.gz", "rt", encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    unique = set()
    for row in rows:
        seed = int(row["seed"])
        key = (seed, datetime.fromisoformat(row["time"]))
        require(key not in unique, "duplicate forecast")
        unique.add(key)
        require(float(row["level"]) == float(row["naive"]), "persistence mismatch")
        groups[(seed, int(row["week"]))].append(row)
    require(len({seed for seed, _ in groups}) == 6 and len(groups) == 18, "scenario count")
    verify_metrics(rows, result["pooled"])
    checks = []
    for week in result["weekly"]:
        group = groups.pop((week["seed"], week["week"]))
        ts = [datetime.fromisoformat(r["time"]) for r in group]
        require(
            len(ts) == 672
            and all(b - a == timedelta(minutes=15) for a, b in zip(ts, ts[1:], strict=False)),
            "weekly coverage",
        )
        m = week["metrics"]
        verify_metrics(group, m)
        c = m[candidate]
        gates = dict(
            bias=abs(c["bias"]) <= 3,
            naive=c["mae"] < m["naive"]["mae"],
            incumbent=c["mae"] < m["incumbent"]["mae"],
            low=c["low_count"] == 0 or c["low_mae"] <= m["incumbent"]["low_mae"],
        )
        require(gates == week["gates"], "weekly gate mismatch")
        checks.append(gates)
    require(not groups, "missing weeks")
    for name, total in result["weekly_bias_passes"].items():
        require(
            sum(abs(w["metrics"][name]["bias"]) <= 3 for w in result["weekly"]) == total,
            "bias count",
        )
    for k, total in result["weekly_gate_passes"].items():
        require(sum(g[k] for g in checks) == total, "gate count")
    passed = sum(all(g.values()) for g in checks)
    require(
        result["all_gates"] == passed and result["advance"] == (passed == 18), "decision mismatch"
    )
    return len(rows), passed


if __name__ == "__main__":
    for directory, candidate in [(OUT, "level_added"), (OUT / "center", "centered")]:
        count, passed = verify(directory, candidate)
        print(f"{candidate} verified {count} predictions, {passed}/18 weeks met every gate")
    print("Archive metrics only. Model identity and inference require the full project audit.")
