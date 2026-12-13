"""Frozen offline comparison of leak diagnoses and worker notification decisions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import study_leak_timing as study
from evaluate_anomaly_timing import LIMITS
from study_level_ablation import digest, json_write

from wlm.alerts.engine import plan_transitions
from wlm.alerts.rules import AlertPolicy, AlertSignal, evaluate_alerts, rearmed_alert_types
from wlm.models.anomaly import apply_persistence_filter

OUT = study.ROOT / "reports/success/anomaly_dispatch"
BUNDLE = study.ROOT / "models/serving_cache/wlm-anomaly-iforest"
STAGE = ("2037-01-01", 901000, 8, 6)
ARMS = ("api", "single", "persistent")
TYPES = {
    "slow": "ANOMALY_LEAK",
    "burst": "ANOMALY_LEAK",
    "sensor_blocked": "SENSOR_BLOCKED",
    "sensor_frozen": "SENSOR_FROZEN",
}
DIAG = {
    "slow": "leak_suspected",
    "burst": "leak_suspected",
    "sensor_blocked": "sensor_blocked",
    "sensor_frozen": "sensor_frozen",
}


def generate(task):
    i, cache = task
    study.STAGES["dispatch"] = STAGE
    model = study.AnomalyBundle.load(BUNDLE)
    raw, frame, events = study.generate("dispatch", i, model)
    features = study.build_anomaly_features(
        study.resample_to_grid(raw), raw=raw, profile=model.profile
    )
    flags = model.detector.predict(features, apply_persistence=False)
    data = pd.DataFrame(
        dict(
            time=features.time,
            raw_flag=flags,
            persistent_flag=apply_persistence_filter(flags),
            min_flow=features.min_outflow_6h,
            night=features.night_outflow_lph,
            api=study.diagnose_dataframe(features),
            single=study.diagnose_dataframe(features, flags),
            persistent=study.diagnose_dataframe(features, apply_persistence_filter(flags)),
        )
    )
    matched = data.set_index("time").loc[frame.time]
    assert matched.persistent.tolist() == frame.current.tolist()
    seed = STAGE[1] + i
    data.to_parquet(cache / f"{seed}.parquet", index=False)
    json_write(cache / f"{seed}.json", events)
    if i == 0:
        raw.to_parquet(cache / "sample.parquet", index=False)
    return seed


def prepare(cache):
    cache.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        print(list(pool.map(generate, [(i, cache) for i in range(sum(STAGE[2:]))])))


def decisions(times, diagnoses, policy):
    """Only replay diagnosis-dependent alert types on the complete quarter-hour grid."""
    active, last = {}, {}
    normal = healthy = 0
    history = ()
    tracked = set(TYPES.values()) | {"ANOMALY_CONSUMPTION"}
    for i, (t, d) in enumerate(zip(times, diagnoses, strict=True)):
        history = (d, *history[:2])
        normal = normal + 1 if d == "normal" else 0
        healthy = healthy + 1 if not d.startswith("sensor_") else 0
        signal = AlertSignal(
            device_id="tank-01",
            level_pct=60,
            volume_l=707,
            autonomy_profile_h=60,
            forecast_eta_h=None,
            forecast_6h_pct=55,
            forecast_24h_pct=50,
            low_confidence=False,
            diagnoses=history,
            normal_streak_hours=max(0, normal - 1) / 4,
            healthy_sensor_streak_hours=max(0, healthy - 1) / 4,
        )
        candidates = [c for c in evaluate_alerts(signal, policy) if c.alert_type in tracked]
        plan = plan_transitions(
            candidates, active, last, rearmed_alert_types(signal, policy), policy.cooldowns_hours, t
        )
        active = {k: v for k, v in active.items() if v not in plan.resolve_ids}
        for c in plan.create:
            last[c.alert_type] = t
            active[c.alert_type] = i * 10 + len(active)
        yield {c.alert_type for c in plan.create}


def first_delay(times, mask, onset, end):
    valid = times[mask & times.ge(onset) & times.lt(end)]
    return (valid.iloc[0] - onset).total_seconds() / 60 if len(valid) else None


def evaluate(data, events, arm, policy):
    times = data.time
    assert times.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    labels = data[arm]
    created = list(decisions(times, labels, policy))
    new = {
        k: pd.Series([k in c for c in created], index=data.index)
        for k in set(TYPES.values()) | {"ANOMALY_CONSUMPTION"}
    }
    start = pd.Timestamp(STAGE[0], tz="UTC") + pd.Timedelta(days=3)
    window = times.ge(start) & times.lt(start + pd.Timedelta(days=28))
    assert window.sum() == 2688
    result = []
    for ev in events:
        k = ev["kind"]
        onset, end = pd.Timestamp(ev["start"]), pd.Timestamp(ev["end"])
        flag = labels.eq(DIAG[k])
        first = first_delay(times, flag & ~flag.shift(fill_value=False), onset, end)
        decision = new[TYPES[k]]
        if k in ("burst", "slow"):
            # Both confirmation votes must come from the event.
            votes = (flag & times.ge(onset)).rolling(3, min_periods=1).sum()
            decision = decision & votes.ge(policy.thresholds["leak_confirmation_steps"])
        delay = first_delay(times, decision, onset, end)
        until = times.ge(onset) & times.lt(end) & times.le(onset + pd.Timedelta(minutes=LIMITS[k]))
        result.append(
            dict(
                **ev,
                first_minutes=first,
                decision_minutes=delay,
                raw_hits=int(data.loc[until, "raw_flag"].sum()),
                persistent_hits=int(data.loc[until, "persistent_flag"].sum()),
                max_min_flow=float(data.loc[until, "min_flow"].max()),
                max_night=float(data.loc[until, "night"].max()),
            )
        )
    return dict(
        raw_hits=int(data.loc[window, "raw_flag"].sum()),
        persisted_hits=int(data.loc[window, "persistent_flag"].sum()),
        changed_diagnoses=int((window & labels.ne(data.api)).sum()),
        events=result,
        starts={k: int((mask & window).sum()) for k, mask in sorted(new.items())},
    )


def summarize(runs):
    rows = [e for run in runs for e in run["events"]]
    controls = [r for r in runs if not r["events"]]
    assert len(controls) == STAGE[3]
    stats = {}
    for k in TYPES:
        group = [e for e in rows if e["kind"] == k]

        def timely(field):
            return sum(e[field] is not None and e[field] <= LIMITS[k] for e in group)

        stats[k] = dict(
            n=len(group),
            raw_events=sum(e["raw_hits"] > 0 for e in group),
            persisted_events=sum(e["persistent_hits"] > 0 for e in group),
            timely_flags=timely("first_minutes"),
            timely_decisions=timely("decision_minutes"),
            eventual=sum(e["decision_minutes"] is not None for e in group),
        )
    return dict(
        events=stats,
        changed_diagnoses=sum(r["changed_diagnoses"] for r in runs),
        raw_hits=sum(r["raw_hits"] for r in runs),
        persisted_hits=sum(r["persisted_hits"] for r in runs),
        control_weeks=4 * len(controls),
        control_starts={k: sum(r["starts"][k] for r in controls) for k in controls[0]["starts"]},
    )


def service_checks(data, events, cache):
    from types import SimpleNamespace

    from wlm.serving.service import InferenceService, Settings

    model = study.AnomalyBundle.load(BUNDLE)
    service = InferenceService(
        registry_service=SimpleNamespace(get_container=lambda: SimpleNamespace(anomaly=model)),
        settings=Settings(_env_file=None),
    )
    raw = pd.read_parquet(cache / "sample.parquet")
    raw["ts"] = pd.to_datetime(raw.ts, utc=True)
    times = [pd.Timestamp(e["start"]).ceil("15min") + pd.Timedelta(minutes=45) for e in events]
    times += data.loc[data.api.ne(data.persistent), "time"].head(4).tolist()
    records = []
    for t in times:
        readings = raw[raw.ts.between(t - pd.Timedelta(days=8), t)]
        response = service.generate_anomaly("tank-01", t, raw_telemetry=readings)
        row = data.loc[data.time.eq(t)].iloc[0]
        assert response.as_of == t and response.diagnosis == row.api
        records.append(
            dict(
                time=t.isoformat(),
                api=row.api,
                persistent=row.persistent,
                is_anomaly=response.is_anomaly,
            )
        )
    return records


def run(cache):
    policy = AlertPolicy.load(study.ROOT / "config/alerts.yaml")
    runs = {a: [] for a in ARMS}
    for i in range(sum(STAGE[2:])):
        seed = STAGE[1] + i
        data = pd.read_parquet(cache / f"{seed}.parquet")
        events = json.loads((cache / f"{seed}.json").read_text())
        if i == 0:
            checks = service_checks(data, events, cache)
        for arm in ARMS:
            runs[arm].append(dict(seed=seed, **evaluate(data, events, arm, policy)))
    summary = {a: summarize(v) for a, v in runs.items()}
    paths = [
        Path(__file__),
        Path(study.__file__),
        BUNDLE / "detector.joblib",
        BUNDLE / "profile.json",
    ]
    paths.extend(
        study.ROOT / p
        for p in [
            "params.yaml",
            "config/tank.yaml",
            "config/alerts.yaml",
            "src/wlm/alerts/rules.py",
            "src/wlm/alerts/engine.py",
            "src/wlm/models/rules.py",
            "src/wlm/models/anomaly.py",
            "src/wlm/features/anomaly.py",
            "src/wlm/data/generator.py",
            "src/wlm/serving/service.py",
            "scripts/evaluate_anomaly_timing.py",
        ]
    )
    hashes = {p.resolve().relative_to(study.ROOT.resolve()).as_posix(): digest(p) for p in paths}
    json_write(
        OUT / "audit.json",
        dict(stage=STAGE, hashes=hashes, summary=summary, service_checks=checks, runs=runs),
    )
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.cache)
    run(args.cache)
