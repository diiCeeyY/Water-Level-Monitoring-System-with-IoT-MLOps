"""Reconcile decision counts with the saved reserve and demand data."""

import json
from pathlib import Path

import study_reserve_sizing as study


def main():
    freeze = json.loads((study.OUT / "freeze.json").read_text())
    assert freeze["script"] == study.ref.digest(Path(study.__file__))
    report = json.loads((study.OUT / "evaluation.json").read_text())
    assert {r["seed"] for r in report["runs"]} == set(range(1110000, 1110024))
    assert len(report["runs"]) == 24
    for factor, summary in report["summary"].items():
        rows = [r for r in report["runs"] if r["factor"] == float(factor)]
        assert len(rows) == 12
        for r in rows:
            assert [tuple(c["band_pct"]) for c in r["cases"]] == list(study.BANDS)
        for policy, totals in summary.items():
            cases = [case for r in rows for case in r["cases"]]
            times = [c["policies"][policy]["crossing_min"] for c in cases]
            for c, t in zip(cases, times, strict=True):
                reserve = c["policies"][policy]["reserve_l"]
                assert (t is not None and t <= 360) == (c["demand_6h_l"] >= reserve - 1e-8)
                assert (t is not None) == (c["demand_24h_l"] >= reserve - 1e-8)
            assert totals["cases"] == len(cases)
            assert totals["within_six"] == sum(t is not None and t <= 360 for t in times)
            assert totals["crossings"] == sum(t is not None for t in times)
            for metric in ("starts", "runtime_min"):
                assert totals[metric] == sum(r["healthy"][policy][metric] for r in rows)
    print("Schedule, paired outcomes and pump totals verified")


if __name__ == "__main__":
    main()
