"""Independently recompute weekly errors and decision gates from saved origins."""

import gzip
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from check_forecast_center import fingerprints_center
from study_level_ablation import OUT, TARGET, digest, fingerprints, json_write


def audit(directory, control, candidate):
    protocol = json.loads((directory / "protocol.json").read_text())
    stats = json.loads((directory / "evaluation.json").read_text())
    assert protocol["hashes"] == (fingerprints() if directory == OUT else fingerprints_center())
    assert digest(directory / "protocol.json") == stats["protocol_hash"]
    assert digest(directory / "origins.csv.gz") == stats["origins_hash"]
    frame = pd.read_csv(directory / "origins.csv.gz", parse_dates=["time"])
    assert not frame.duplicated(["seed", "time"]).any()
    assert len(frame) == 18 * 672 and frame.seed.nunique() == 6
    assert frame.level.eq(frame.naive).all()
    seed_effects = []
    for seed, g in frame.groupby("seed"):
        err = g[[candidate, control, "incumbent"]].sub(g[TARGET], axis=0)
        seed_effects.append(
            dict(
                seed=int(seed),
                mae_change_vs_control=err[candidate].abs().mean() - err[control].abs().mean(),
                mae_change_vs_incumbent=err[candidate].abs().mean() - err.incumbent.abs().mean(),
            )
        )
    checks = []
    for r in stats["weekly"]:
        g = frame[(frame.seed == r["seed"]) & (frame.week == r["week"])]
        assert len(g) == 672 and g.time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
        errors = g[[candidate, control, "incumbent", "naive"]].sub(g[TARGET], axis=0)
        low = errors.loc[g.level < 40].abs().mean()
        mae = errors.abs().mean()
        bias = errors.mean()
        for name in errors:
            m = r["metrics"][name]
            np.testing.assert_allclose(
                [m["mae"], m["bias"], m["low_mae"]],
                [mae[name], bias[name], low[name]],
                atol=1e-9,
                rtol=0,
            )
        gates = dict(
            naive=mae[candidate] < mae.naive,
            incumbent=mae[candidate] < mae.incumbent,
            low=low[candidate] <= low.incumbent,
            bias=abs(bias[candidate]) <= 3,
        )
        assert r["gates"] == gates
        checks.append(all(gates.values()))
    assert (
        len(checks) == 18 and stats["all_gates"] == sum(checks) and stats["advance"] == all(checks)
    )
    return dict(
        per_seed=seed_effects,
        all_pass=sum(checks),
        worst_weekly_abs_bias={
            name: max(abs(r["metrics"][name]["bias"]) for r in stats["weekly"])
            for name in [candidate, control, "incumbent"]
        },
    )


if __name__ == "__main__":
    trained = json.loads(gzip.decompress((OUT / "models.json.gz").read_bytes()))
    for loss in ["l1", "l2"]:
        base = lgb.Booster(model_str=trained["refit"][loss]).feature_name()
        added = lgb.Booster(model_str=trained["level_added"][loss]).feature_name()
        assert added == [*base, "level"] and not any(x.startswith("target") for x in added)
    json_write(
        OUT / "audit.json",
        dict(
            level=audit(OUT, "refit", "level_added"),
            center=audit(OUT / "center", "uncentered", "centered"),
        ),
    )
