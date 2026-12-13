"""Check paired low-level metrics, gate rules and temporal isolation."""

from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import study_level_ablation

    return study_level_ablation


def test_signed_error_and_issue_level_cutoff(study):
    f = pd.DataFrame(
        {
            "level": [39.0, 40.0, 80.0],
            study.TARGET: [70.0, 35.0, 60.0],
            "candidate": [67.0, 40.0, 61.0],
        }
    )
    assert study.metrics(f, "candidate") == dict(n=3, mae=3.0, bias=1.0, low_count=1, low_mae=3.0)
    assert study.metrics(f.iloc[1:], "candidate")["low_mae"] is None


def test_gates_are_strict_for_mae_and_inclusive_for_bias(study):
    stats = {
        "incumbent": dict(mae=9.0, low_mae=4.0),
        "naive": dict(mae=15.0),
        "level_added": dict(mae=8.0, low_mae=4.0, bias=-3.0, low_count=7),
    }
    assert all(study.gates(stats).values())
    stats["level_added"].update(mae=9.0, low_mae=4.1, bias=3.01)
    assert study.gates(stats) == dict(incumbent=False, low=False, bias=False, naive=True)


def test_stages_are_independent(study):
    from prepare_level_study import STAGES

    seen = set()
    last = None
    for date, first, n in STAGES.values():
        seeds = set(range(first, first + n))
        assert not seeds.intersection(seen)
        seen.update(seeds)
        start = pd.Timestamp(date)
        if last is not None:
            assert last < start
        last = start + pd.Timedelta(days=30)


def test_both_models_receive_the_same_calibration_weight(study):
    f = pd.DataFrame(
        {"refit_l1": [40.0], "refit_l2": [60.0], "level_added_l1": [50.0], "level_added_l2": [70.0]}
    )
    study.combine(f, 0.25)
    assert f.at[0, "refit"] == 45.0 and f.at[0, "level_added"] == 55.0


def test_center_uses_only_previously_issued_predictions(study):
    from check_forecast_center import centered

    p = pd.Series([60.0] * 96 + [80.0, 90.0])
    result = centered(p, 64.0, 24, 0.5)
    assert result.iloc[:96].isna().all()
    assert result.iloc[96] == 82.0
    p.iloc[97] = 0.0
    assert centered(p, 64.0, 24, 0.5).iloc[96] == 82.0


def test_independent_center_histories(study):
    from check_forecast_center import apply

    data = pd.DataFrame(
        {
            "seed": [1] * 97 + [2] * 97,
            "uncentered": [60.0] * 97 + [70.0] * 97,
            "week": ([0] * 96 + [1]) * 2,
        }
    )
    scored = apply(data, 65.0, 24, 1.0)
    assert scored.level_added.tolist() == [65.0, 65.0]


def test_archive_verifies_both_studies(study):
    from verify_forecast_archive import OUT, verify

    assert verify(OUT, "level_added") == (12096, 8)
    assert verify(OUT / "center", "centered") == (12096, 4)


def test_archive_rejects_wrong_gate_count(study, tmp_path):
    import json
    import shutil

    from verify_forecast_archive import OUT, verify

    for name in ["protocol.json", "origins.csv.gz"]:
        shutil.copyfile(OUT / name, tmp_path / name)
    report = json.loads((OUT / "evaluation.json").read_bytes())
    report["all_gates"] += 1
    (tmp_path / "evaluation.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="decision mismatch"):
        verify(tmp_path, "level_added")
