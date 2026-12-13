"""Unit tests for model bundles and promotion gate."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from wlm.models.anomaly import AnomalyDetector
from wlm.models.bundle import AnomalyBundle, ForecastBundle
from wlm.training.gate import evaluate_anomaly_gate, evaluate_forecast_gate


def test_forecast_bundle_save_load_predict(tmp_path):
    # Dummy Ridge model
    model = Ridge()
    X = np.array([[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]])
    y = np.array([12.0, 22.0, 32.0])
    model.fit(X, y)

    feature_cols = ["level", "pump_frac_now"]
    profile = pd.DataFrame([{"local_hour": 12, "is_weekend": False, "expected_outflow_lph": 20.0}])

    bundle = ForecastBundle(
        model=model,
        horizon="6h",
        feature_cols=feature_cols,
        profile=profile,
        model_name="wlm-forecast-6h",
        version="1",
        reference_features=pd.DataFrame(
            {
                "level": [10.0, 20.0],
                "pump_frac_6h": [0.0, 0.1],
            }
        ),
    )

    save_dir = tmp_path / "bundle_6h"
    bundle.save(save_dir)

    loaded = ForecastBundle.load(save_dir)
    assert loaded.horizon == "6h"
    assert loaded.model_name == "wlm-forecast-6h"
    assert loaded.feature_cols == feature_cols
    assert loaded.feature_set_hash == bundle.feature_set_hash
    pd.testing.assert_frame_equal(loaded.reference_features, bundle.reference_features)

    manifest = loaded.metadata["reference_manifest"]
    reference = save_dir / "reference_features.parquet"
    assert manifest["sha256"] == hashlib.sha256(reference.read_bytes()).hexdigest()
    assert manifest["rows"] == 2
    assert manifest["feature_schema"] == ["level", "pump_frac_6h"]
    loaded.reference_features.assign(level=0).to_parquet(reference, index=False)
    with pytest.raises(ValueError, match="reference data"):
        ForecastBundle.load(save_dir)
    loaded.reference_features = None
    loaded.save(save_dir)
    assert not reference.exists()
    assert "reference_manifest" not in ForecastBundle.load(save_dir).metadata

    # Predict on test features
    test_df = pd.DataFrame([{"level": 25.0, "pump_frac_now": 1.5}])
    preds = loaded.predict(test_df)
    assert len(preds) == 1
    assert 20.0 < preds[0] < 35.0


def test_forecast_bundle_applies_bias_blend(tmp_path):
    model = Ridge()
    X = np.array([[10.0], [20.0], [30.0]])
    y = np.array([12.0, 22.0, 32.0])
    model.fit(X, y)

    bundle = ForecastBundle(
        model=model,
        horizon="24h",
        feature_cols=["level"],
        profile=pd.DataFrame(),
        model_name="wlm-forecast-24h",
        metadata={
            "bias_blend_weight": 0.35,
            "bias_blend_feature": "level",
        },
    )
    test_df = pd.DataFrame([{"level": 50.0}])
    raw = float(model.predict(test_df[["level"]].to_numpy(dtype=float))[0])
    corrected = float(bundle.predict(test_df)[0])
    assert corrected == np.clip(0.65 * raw + 0.35 * 50.0, 0.0, 100.0)


def test_forecast_bundle_loads_legacy_bundle_without_reference_features(tmp_path):
    model = Ridge().fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    bundle = ForecastBundle(
        model=model,
        horizon="6h",
        feature_cols=["level"],
        profile=pd.DataFrame(),
        model_name="wlm-forecast-6h",
    )

    loaded = ForecastBundle.load(bundle.save(tmp_path / "legacy"))

    assert loaded.reference_features is None


def test_anomaly_bundle_save_load_score(tmp_path):
    cols = ["net_rate_pph_1h", "dist_std_1h"]
    detector = AnomalyDetector.create(cols, n_estimators=10)
    # Fit detector on dummy 2D data
    X = pd.DataFrame(
        {
            "net_rate_pph_1h": [0.0, -1.0, 0.5, -0.2],
            "dist_std_1h": [0.2, 0.25, 0.22, 0.19],
        }
    )
    detector.fit(X)
    detector.threshold = 0.55

    profile = pd.DataFrame([{"local_hour": 12, "is_weekend": False, "expected_outflow_lph": 20.0}])
    bundle = AnomalyBundle(
        detector=detector,
        model_name="wlm-anomaly-iforest",
        version="2",
        profile=profile,
    )
    save_dir = tmp_path / "bundle_anomaly"
    bundle.save(save_dir)

    loaded = AnomalyBundle.load(save_dir)
    assert loaded.model_name == "wlm-anomaly-iforest"
    assert loaded.version == "2"
    pd.testing.assert_frame_equal(loaded.profile, profile)

    score_res = loaded.score_step(X.iloc[[0]])
    assert "anomaly_score" in score_res
    assert "threshold" in score_res
    assert "is_anomaly" in score_res


def test_forecast_gate_conditions():
    # 1. Condition A fails (worse than persistence)
    p_metrics = {"mae": 15.0, "bias": 0.5}
    c_metrics_bad_a = {"mae": 16.0, "bias": 0.5}
    res_a = evaluate_forecast_gate(c_metrics_bad_a, p_metrics)
    assert not res_a.promoted
    assert any("Condition A" in r for r in res_a.reasons)

    # 2. Condition B fails (not 5% better than champion)
    champ_metrics = {"mae": 10.0, "bias": 0.2}
    c_metrics_bad_b = {"mae": 9.8, "bias": 0.2}  # 9.8 > 0.95 * 10 = 9.5
    res_b = evaluate_forecast_gate(c_metrics_bad_b, p_metrics, champion_metrics=champ_metrics)
    assert not res_b.promoted
    assert any("Condition B" in r for r in res_b.reasons)

    # 3. Condition C fails (bias too high)
    c_metrics_bad_c = {"mae": 8.0, "bias": 2.5}
    res_c = evaluate_forecast_gate(c_metrics_bad_c, p_metrics, champion_metrics=champ_metrics)
    assert not res_c.promoted
    assert any("Condition C" in r for r in res_c.reasons)

    # 4. Condition D fails (feature hash mismatch)
    c_metrics_good = {"mae": 9.0, "bias": 0.5}
    res_d = evaluate_forecast_gate(
        c_metrics_good, p_metrics, champion_metrics=champ_metrics, feature_hash_match=False
    )
    assert not res_d.promoted
    assert any("Condition D" in r for r in res_d.reasons)

    # 5. Condition E fails (smoke test failed)
    res_e = evaluate_forecast_gate(
        c_metrics_good, p_metrics, champion_metrics=champ_metrics, smoke_test_passed=False
    )
    assert not res_e.promoted
    assert any("Condition E" in r for r in res_e.reasons)

    # 6. All pass without prior champion
    res_no_champ = evaluate_forecast_gate(c_metrics_good, p_metrics, champion_metrics=None)
    assert res_no_champ.promoted

    # 7. All pass with prior champion
    res_with_champ = evaluate_forecast_gate(
        c_metrics_good, p_metrics, champion_metrics=champ_metrics
    )
    assert res_with_champ.promoted

    missing_metrics = evaluate_forecast_gate({"mae": 9.0}, p_metrics)
    assert not missing_metrics.promoted
    assert any("finite" in reason for reason in missing_metrics.reasons)


def test_forecast_gate_rejects_normal_bias_and_low_level_regressions():
    persistence = {"mae": 15.0, "mae_low": 20.0}
    champion = {"mae": 10.0}

    bad_normal_bias = evaluate_forecast_gate(
        {"mae": 8.0, "bias": 0.1, "normal_bias": -3.1, "mae_low": 18.0},
        persistence,
        champion,
        max_abs_normal_bias=2.0,
    )
    assert not bad_normal_bias.promoted
    assert any("Condition C2" in reason for reason in bad_normal_bias.reasons)

    bad_low_level = evaluate_forecast_gate(
        {"mae": 8.0, "bias": 0.1, "normal_bias": 0.5, "mae_low": 20.1},
        persistence,
        champion,
        max_abs_normal_bias=2.0,
    )
    assert not bad_low_level.promoted
    assert any("Condition C3" in reason for reason in bad_low_level.reasons)


def test_anomaly_gate_conditions():
    # Pass
    good_metrics = {"leak_recall": 1.0, "sensor_recall": 0.98, "false_alarms_per_week": 0.2}
    res_good = evaluate_anomaly_gate(good_metrics)
    assert res_good.promoted

    # Fail on leak recall
    bad_leak = {"leak_recall": 0.85, "sensor_recall": 0.98, "false_alarms_per_week": 0.2}
    assert not evaluate_anomaly_gate(bad_leak).promoted

    # Fail on false alarms
    bad_fa = {"leak_recall": 1.0, "sensor_recall": 0.98, "false_alarms_per_week": 2.5}
    assert not evaluate_anomaly_gate(bad_fa).promoted

    assert not evaluate_anomaly_gate({}).promoted
