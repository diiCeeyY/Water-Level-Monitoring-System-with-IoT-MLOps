"""Shadow-only outage risk check. No changes to production ETA or alert policy."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from evaluate_crossing_risk_followup import (
    ROOT,
    alert_metrics,
    build_issue_features,
    candidate_alerts,
    generation_params,
    json_write,
    load_forecasters,
)
from study_level_ablation import digest

from wlm.alerts.rules import AlertPolicy
from wlm.data.generator import generate_dataset
from wlm.features.grid import resample_to_grid
from wlm.models.autonomy import compute_a2_profile_based, compute_a3_forecast_crossing
from wlm.tank import load_tank_config
from wlm.training.evaluate_early_warning import find_critical_crossings

OUT = ROOT / "reports/success/worker_warning"
STAGES = {"calibration": ("2042-04-01", 952000, 4), "evaluation": ("2042-07-01", 953000, 12)}
H = pd.Timedelta(hours=1)


def fallback(eta, no_flow, profile_eta, limit):
    """Only a missing ETA and confirmed pump failure allow conditional risk."""
    return eta is None and no_flow and 0 < profile_eta <= limit


def check(task):
    stamp, seed, outage = task
    first = pd.Timestamp(stamp, tz="UTC")
    six, day, _ = load_forecasters()
    policy = AlertPolicy.load(ROOT / "config/alerts.yaml")
    params = generation_params(seed, 15, [9, 4, 2])
    params["start_time"] = first.isoformat()
    if outage:
        params["event_catalogue"] = {
            "supply_outage": dict(
                event_type="supply_outage", split_counts=[0, 1, 0], duration_hours=[50, 50]
            )
        }
    raw, events = generate_dataset(params, load_tank_config(ROOT / "config/tank.yaml"))
    raw["ts"] = pd.to_datetime(raw.ts, utc=True)
    f, diag = build_issue_features(raw, profile=six.profile)
    grid = resample_to_grid(raw).reset_index(drop=True)
    assert f.time.equals(grid.time)
    n = int(policy.thresholds["pump_no_flow_confirmation_steps"])
    f["dry"] = diag.eq("pump_no_flow").rolling(n).sum().eq(n)
    f["safe"] = grid.valid_frac.ge(0.8) & ~diag.str.startswith("sensor_")
    f["volume"] = grid.volume_l
    f = f.loc[f.time.ge(first + 7 * 24 * H) & f.time.lt(first + 13 * 24 * H)].copy()
    assert len(f) == 576
    f["six"] = six.predict(f)
    f["day"] = day.predict(f)
    limit = policy.thresholds["predicted_warning_hours"]
    flags = []
    for r in f.itertuples():
        eta = compute_a3_forecast_crossing(r.level, r.six, r.day)
        conditional = compute_a2_profile_based(r.volume, r.time, six.profile) if r.dry else 0.0
        flags.append(
            (eta is not None and 0 < eta <= limit, fallback(eta, r.dry, conditional, limit))
        )
    baseline, extra = zip(*flags, strict=True)
    onset = pd.Timestamp(events.start_time.iloc[0]) if outage else None
    crossings = find_critical_crossings(raw)
    targets = [
        t for t in crossings if outage and onset <= t < pd.Timestamp(events.end_time.iloc[0])
    ]
    row = dict(
        seed=seed,
        outage=outage,
        onset=onset.isoformat() if outage else None,
        control_crossings=0 if outage else len(crossings),
        eligible_dry_ticks=int((f.dry & f.safe).sum()),
    )
    for key, signal in [
        ("baseline", baseline),
        ("conditional", [a or b for a, b in zip(baseline, extra, strict=True)]),
    ]:
        alerts = candidate_alerts(
            times=f.time,
            levels=f.level.to_numpy(),
            eligible=f.safe.to_numpy(),
            scores=pd.Series(signal).to_numpy(dtype=float),
            threshold=1.0,
        )
        matches, _ = alert_metrics(alerts, targets)
        _, false = alert_metrics(alerts, crossings)
        for m, t in zip(matches, targets, strict=True):
            m.pop("risk_score", None)
            m["after_onset_timely"] = any(
                max(onset, t - 48 * H) <= a["time"] <= t - 6 * H for a in alerts
            )
        row[key] = dict(
            decisions=[a["time"].isoformat() for a in alerts], matches=matches, false=false
        )
    return row


def main():
    for stage, (stamp, seed, n) in STAGES.items():
        tasks = [(stamp, seed + i, flag) for i in range(n) for flag in [False, True]]
        with ProcessPoolExecutor(max_workers=4) as pool:
            runs = list(pool.map(check, tasks))
        summary = {}
        for key in ("baseline", "conditional"):
            events = [m for r in runs for m in r[key]["matches"]]
            false = sum(r[key]["false"] for r in runs if not r["outage"])
            summary[key] = dict(
                crossings=len(events),
                timely=sum(m["meets_6h"] for m in events),
                timely_after_onset=sum(m["after_onset_timely"] for m in events),
                control_days=n * 6,
                false=false,
                weekly=false * 7 / (n * 6),
            )
        json_write(
            OUT / f"{stage}.json", dict(script=digest(Path(__file__)), summary=summary, runs=runs)
        )
        print(stage, summary, flush=True)


if __name__ == "__main__":
    main()
