"""Offline demand acceleration study with pre-shift credits reported separately."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from evaluate_crossing_risk_followup import alert_metrics, candidate_alerts
from prepare_shift_windows import DEST, HOUR, ROOT, STAGES, THRESHOLD, hashes, json_write


def acceleration(frame, steps):
    """Compare trailing consumption to the same interval on seven prior days."""
    loss = frame.meter.diff(steps)
    prior = pd.concat([loss.shift(96 * i) for i in range(1, 8)], axis=1)
    typical = prior.median(axis=1).clip(lower=0)
    # Require multiple draw intervals so one household draw cannot dominate.
    draws = frame.meter.diff().ge(4).rolling(steps).sum()
    score = loss / (typical + 10.0)
    return score.where((draws >= 3) & (prior.count(axis=1) >= 5), 0.0).fillna(0.0)


def load(stage, cache):
    date, first, n = STAGES[stage]
    start = pd.Timestamp(date, tz="UTC") + 7 * 24 * HOUR
    for i in range(n):
        for name in ["ordinary", "shift"]:
            stem = cache / f"{first + i}_{name}"
            meta = json.loads(stem.with_suffix(".json").read_text())
            frame = pd.read_parquet(stem.with_suffix(".parquet"))
            assert meta["seed"] == first + i and meta["scenario"] == name
            assert frame.time.min() <= start and frame.time.diff().dropna().eq(HOUR / 4).all()
            assert frame.time.max() >= start + 8 * 24 * HOUR - HOUR
            for steps in (4, 8, 12):
                frame[str(steps)] = acceleration(frame, steps)
            yield frame, meta, start


def evaluate(frame, meta, start, choice):
    end = start + 6 * 24 * HOUR
    shift = pd.Timestamp(meta["shift"])
    divergence = pd.Timestamp(meta["divergence"])
    ordinary = meta["scenario"] == "ordinary"
    crossing_times = [pd.Timestamp(s) for s in meta["crossings"]]
    scored = [c for c in crossing_times if (start if ordinary else shift) <= c < end]
    window = frame.time.ge(start) & frame.time.lt(end)
    base = frame.score.ge(THRESHOLD) | ((frame.votes >= 2) & (frame.duty >= 0.5))
    extra = pd.Series(False, index=frame.index)
    if choice:
        # Confirm only the v2 branch, preserving the recurrence trigger.
        high = frame.score.ge(THRESHOLD) & frame.eligible & frame.level.gt(15)
        count = choice["confirm"]
        persistent = high.rolling(count).sum().eq(count)
        base = (frame.score.ge(THRESHOLD) & (persistent | frame.level.le(25))) | (
            (frame.votes >= 2) & (frame.duty >= 0.5)
        )
        extra = frame[str(choice["steps"])].ge(choice["multiple"])
    alerts = candidate_alerts(
        times=frame.time[window],
        levels=frame.level[window].to_numpy(),
        eligible=frame.eligible[window].to_numpy(),
        scores=(base | extra)[window].astype(float).to_numpy(),
        threshold=1.0,
    )
    for a in alerts:
        a.pop("risk_score")
    matches, _ = alert_metrics(alerts, scored)
    _, false = alert_metrics(alerts, crossing_times)
    for match, t in zip(matches, scored, strict=True):
        match.pop("risk_score", None)
        matches_after = [
            a for a in alerts if max(divergence, t - 48 * HOUR) <= a["time"] <= t - 6 * HOUR
        ]
        match["timely_after_divergence"] = bool(matches_after) if not ordinary else None
        match["opportunity"] = (
            bool(divergence.ceil("15min") <= t - 6 * HOUR) if not ordinary else None
        )
    return dict(
        **meta,
        alerts=[a["time"].isoformat() for a in alerts],
        false_episodes=false,
        matches=matches,
    )


def score(runs, choice):
    rows = [evaluate(*run, choice) for run in runs]
    ordinary = [r for r in rows if r["scenario"] == "ordinary"]
    shifted = [r for r in rows if r["scenario"] == "shift"]
    first = [r["matches"][0] for r in shifted if r["matches"]]
    all_events = [m for r in shifted for m in r["matches"]]
    false = sum(r["false_episodes"] for r in ordinary)
    return dict(
        ordinary_days=6 * len(ordinary),
        ordinary_false=false,
        ordinary_crossings=sum(len(r["matches"]) for r in ordinary),
        ordinary_rate=false * 7 / (6 * len(ordinary)),
        crossings=len(all_events),
        timely=sum(m["meets_6h"] for m in all_events),
        post_change_timely=sum(m["timely_after_divergence"] for m in all_events),
        first_crossings=len(first),
        first_opportunities=sum(m["opportunity"] for m in first),
        first_timely=sum(m["timely_after_divergence"] for m in first),
        decisions=sum(len(r["alerts"]) for r in shifted),
        runs=rows,
    )


def fingerprint():
    return dict(
        **hashes(),
        **{
            p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in [Path(__file__), ROOT / "scripts/prepare_shift_windows.py"]
        },
    )


def calibrate(runs, baseline):
    trials = []
    ranking = []
    for steps, confirm in [(n, c) for c in (1, 2, 3) for n in (4, 8, 12)]:
        for multiple in [2, 3, 4, 5, 6, 8, 10, 12, 16]:
            choice = dict(steps=steps, multiple=multiple, confirm=confirm)
            metrics = score(runs, choice)
            metrics.pop("runs")
            trials.append(dict(choice=choice, metrics=metrics))
            if metrics["ordinary_rate"] <= 1 and metrics["timely"] >= baseline["timely"]:
                ranking.append(
                    (
                        (
                            metrics["first_timely"],
                            metrics["post_change_timely"],
                            -metrics["ordinary_false"],
                            -metrics["decisions"],
                            multiple,
                        ),
                        choice,
                    )
                )
    if not ranking:
        raise ValueError("No candidate within calibration budget")
    return dict(
        choice=max(ranking, key=lambda r: r[0])[1],
        trials=trials,
        stages=STAGES,
        hashes=fingerprint(),
        shift_hours_utc=[0, 0, 4, 12],
        objective="Within 1 ordinary false episode/week, maintain existing timely count, "
        "maximize first then total timely decisions after measurable divergence, "
        "then minimize ordinary false episodes and decision count.",
    )


def run(stage, cache):
    path = DEST / "protocol.json"
    if stage == "evaluate":
        frozen = json.loads(path.read_text())
        assert frozen["hashes"] == fingerprint()
    runs = list(load(stage, cache))
    baseline = score(runs, None)
    if stage == "calibrate":
        frozen = calibrate(runs, baseline)
        json_write(path, frozen)
    result = dict(
        stage=stage,
        hashes=fingerprint(),
        choice=frozen["choice"],
        baseline=baseline,
        candidate=score(runs, frozen["choice"]),
    )
    json_write(DEST / f"{stage}.json", result)
    print(result["choice"])
    for k in ["baseline", "candidate"]:
        print(k, {key: v for key, v in result[k].items() if key != "runs"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["calibrate", "evaluate"])
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    run(args.stage, args.cache)
