"""Offline warning experiment. Never change the frozen v2 model or alert services."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from evaluate_crossing_risk_followup import (
    FEATURES,
    MODEL_PATH,
    PROTOCOL_PATH,
    ROOT,
    alert_metrics,
    build_issue_features,
    candidate_alerts,
    generation_params,
    json_write,
    quality_mask,
    sha256_file,
)

from wlm.data.generator import generate_dataset
from wlm.models.bundle import AnomalyBundle
from wlm.tank import load_tank_config
from wlm.training.evaluate_early_warning import find_critical_crossings

OUT = ROOT / "reports/success/warning_history"
STAGES = {"calibrate": ("2029-01-01", 821000, 4), "evaluate": ("2029-04-01", 822000, 6)}
SCENARIOS = ["ordinary", "heavy", "moderate", "outage"]
PROFILE_DIR = ROOT / "models/serving_cache/wlm-anomaly-iforest"
REFERENCE = json.loads(PROTOCOL_PATH.read_text())["candidate"]
THRESHOLD = REFERENCE["risk_score_threshold"]
HOUR = pd.Timedelta(hours=1)


def scenario(stage, name, i):
    date, first, _ = STAGES[stage]
    seed = first + SCENARIOS.index(name) * 100 + i
    cfg = generation_params(seed, 39, [9, 28, 2], initial_level_pct=100 if name == "heavy" else 80)
    cfg["start_time"] = pd.Timestamp(date, tz="UTC").isoformat()
    tank = load_tank_config(ROOT / "config/tank.yaml")
    if name in ("heavy", "moderate"):
        cfg["daily_consumption_multiplier"] = 10 if name == "heavy" else 7
        tank = replace(tank, nominal_flow_lpm=3)
    if name == "outage":
        spec = yaml.safe_load((ROOT / "params.yaml").read_text())["generator"]["event_catalogue"][
            "supply_outage"
        ]
        cfg["event_catalogue"] = {
            "supply_outage": dict(spec, split_counts=[0, 2, 0], duration_hours=[50, 50])
        }
    raw, events = generate_dataset(cfg, tank)
    assert len(events) == (2 if name == "outage" else 0)
    return seed, raw


def prepare(stage, cache, names):
    assert sha256_file(MODEL_PATH) == REFERENCE["model_sha256"]
    model = joblib.load(MODEL_PATH)
    profile = AnomalyBundle.load(PROFILE_DIR).profile
    cache.mkdir(parents=True, exist_ok=True)
    for name in names:
        for i in range(STAGES[stage][2]):
            seed, raw = scenario(stage, name, i)
            raw["ts"] = pd.to_datetime(raw.ts, utc=True)
            features, diagnoses = build_issue_features(raw, profile=profile)
            scores = model.predict_proba(features[FEATURES])[:, 1]
            frame = pd.DataFrame(
                {
                    "time": features.time,
                    "level": features.level,
                    "eligible": quality_mask(features, diagnoses),
                    "score": scores,
                    "pump": features.pump_frac_now,
                }
            )
            assert frame.time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
            crossings = find_critical_crossings(raw)
            frame.to_parquet(cache / f"{seed}.parquet", index=False)
            json_write(
                cache / f"{seed}.json",
                dict(seed=seed, scenario=name, crossings=[t.isoformat() for t in crossings]),
            )
            print(seed, flush=True)


def history_votes(times, crossings, horizon):
    """Count prior days with an observed crossing in the analogous future window."""
    if not 6 < horizon < 24:
        raise ValueError("horizon must keep all matching observations strictly in the past")
    t = pd.DatetimeIndex(times).as_unit("ns").asi8
    c = np.array(sorted(x.value for x in crossings), dtype=np.int64)
    votes = np.zeros(len(t), dtype=int)
    for day in range(1, 8):
        origin = t - day * 24 * HOUR.value
        left = np.searchsorted(c, origin + 6 * HOUR.value, side="left")
        right = np.searchsorted(c, origin + horizon * HOUR.value, side="right")
        votes += right > left
    return votes


def distinct_matches(alerts, crossings):
    # Earliest feasible unused decision. Each warning can cover only one crossing.
    pending = [x["time"] for x in alerts]
    matches = []
    for when in crossings:
        possible = [t for t in pending if 6 * HOUR <= when - t <= 24 * HOUR]
        if possible:
            t = min(possible)
            pending.remove(t)
            matches.append([t.isoformat(), when.isoformat()])
    return matches


def evaluate_run(frame, meta, start, choice):
    crossings = [pd.Timestamp(t) for t in meta["crossings"]]
    end = start + pd.Timedelta(days=28)
    # Full 48h history at first scored crossing and follow-up after last decision.
    in_window = (frame.time >= start - 48 * HOUR) & (frame.time < end)
    levels = frame.level.to_numpy()
    scores = frame.score.to_numpy().copy()
    extra = np.zeros(len(frame), dtype=bool)
    if choice:
        votes = history_votes(frame.time, crossings, choice["hours"])
        duty = frame.pump.rolling(96, min_periods=90).mean().to_numpy()
        extra = (votes >= choice["days"]) & (duty >= 0.5)
        # A separate boolean trigger shares the frozen cooldown and reset state.
        # The assigned value is only a gate input, never a probability.
        scores[extra] = THRESHOLD
    alerts = candidate_alerts(
        times=frame.time[in_window],
        levels=levels[in_window],
        scores=scores[in_window],
        eligible=frame.eligible.to_numpy()[in_window],
        threshold=THRESHOLD,
    )
    scored = [t for t in crossings if start <= t < end]
    issued = [a for a in alerts if start <= a["time"] < end]
    matches, _ = alert_metrics(alerts, scored)
    _, false = alert_metrics(issued, crossings)
    distinct = distinct_matches(alerts, scored)
    details = []
    for a in alerts:
        t = a["time"]
        idx = frame.time.searchsorted(t)
        details.append(
            dict(
                time=t.isoformat(),
                history=bool(extra[idx]),
                v2_score=float(frame.score.iloc[idx]),
                in_window=bool(t >= start),
                future_24h=any(t < x <= t + 24 * HOUR for x in crossings),
            )
        )
    for item in matches:
        item.pop("risk_score", None)
    return dict(
        seed=meta["seed"],
        scenario=meta["scenario"],
        crossings=len(scored),
        timely=sum(m["meets_6h"] for m in matches),
        late=sum(not m["meets_6h"] and m["lead_hours"] is not None for m in matches),
        missed=sum(m["lead_hours"] is None for m in matches),
        distinct_6_24=len(distinct),
        alerts=len(issued),
        false_episodes=false,
        no_next_24h=sum(d["in_window"] and not d["future_24h"] for d in details),
        decisions=details,
        matches=matches,
        distinct_pairs=distinct,
    )


def load_runs(stage, cache):
    date, first, n = STAGES[stage]
    start = pd.Timestamp(date, tz="UTC") + pd.Timedelta(days=9)
    runs = []
    for j, name in enumerate(SCENARIOS):
        for i in range(n):
            seed = first + j * 100 + i
            meta = json.loads((cache / f"{seed}.json").read_text())
            frame = pd.read_parquet(cache / f"{seed}.parquet")
            assert meta["seed"] == seed and meta["scenario"] == name
            assert (
                frame.time.min() <= start - 7 * 24 * HOUR
                and frame.time.max() >= start + 30 * 24 * HOUR - HOUR
            )
            runs.append((frame, meta, start))
    return runs


def summarize(runs, choice):
    details = [evaluate_run(*run, choice) for run in runs]
    summary = {}
    for name in SCENARIOS:
        group = [d for d in details if d["scenario"] == name]
        result = {
            k: sum(x[k] for x in group)
            for k in (
                "crossings",
                "timely",
                "late",
                "missed",
                "distinct_6_24",
                "alerts",
                "false_episodes",
                "no_next_24h",
            )
        }
        result["weeks"] = 4 * len(group)
        result["false_per_week"] = result["false_episodes"] / result["weeks"]
        summary[name] = result
    return {"summary": summary, "runs": details}


def hashes():
    paths = [
        Path(__file__),
        ROOT / "scripts/evaluate_crossing_risk_followup.py",
        ROOT / "params.yaml",
        ROOT / "config/tank.yaml",
        PROTOCOL_PATH,
        ROOT / "src/wlm/models/rules.py",
        ROOT / "src/wlm/features/anomaly.py",
        ROOT / "src/wlm/data/generator.py",
        ROOT / "src/wlm/features/forecasting.py",
        ROOT / "src/wlm/training/evaluate_early_warning.py",
    ]
    out = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for p in paths
    }
    out["v2"] = sha256_file(MODEL_PATH)
    return out


def calibrate(runs):
    base = summarize(runs, None)["summary"]
    trials = []
    ranked = []
    for hours in [12, 16, 20]:
        for days in [2, 3, 4, 5]:
            candidate = {"days": days, "hours": hours}
            summary = summarize(runs, candidate)["summary"]
            trials.append(dict(candidate=candidate, summary=summary))
            if summary["ordinary"]["false_per_week"] > 1:
                continue
            if any(summary[k]["timely"] < base[k]["timely"] for k in ("ordinary", "outage")):
                continue
            heavy = summary["heavy"]
            ranked.append(
                (
                    (
                        heavy["timely"],
                        heavy["distinct_6_24"],
                        -summary["moderate"]["false_episodes"],
                        -heavy["alerts"],
                        days,
                        -hours,
                    ),
                    candidate,
                )
            )
    if not ranked:
        raise RuntimeError("no eligible candidate")
    return dict(
        choice=max(ranked, key=lambda pair: pair[0])[1],
        trials=trials,
        hashes=hashes(),
        stages=STAGES,
        scenarios=SCENARIOS,
        threshold=THRESHOLD,
        baseline=base,
        ordinary_budget=1,
        required_lead_hours=6,
        selection="Require ordinary budget and no ordinary or outage timely loss. "
        "Maximize heavy timely then distinct matches. Minimize moderate false "
        "episodes then heavy alerts. Prefer more days and shorter horizon on ties.",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = OUT / "protocol.json"
    if args.stage == "evaluate":
        frozen = json.loads(protocol.read_text())
        if frozen["hashes"] != hashes():
            raise ValueError("frozen artifact mismatch")
    if not args.reuse:
        prepare(args.stage, args.cache, SCENARIOS)
    runs = load_runs(args.stage, args.cache)
    if args.stage == "calibrate":
        frozen = calibrate(runs)
        json_write(protocol, frozen)
    choice = frozen["choice"]
    output = dict(
        stage=args.stage,
        choice=choice,
        hashes=hashes(),
        baseline=summarize(runs, None),
        combined=summarize(runs, choice),
    )
    json_write(OUT / f"{args.stage}.json", output)
    print(choice, output["combined"]["summary"])


if __name__ == "__main__":
    main()
