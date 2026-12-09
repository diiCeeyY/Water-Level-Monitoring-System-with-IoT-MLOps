from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from wlm.monitoring.policy import (
    PerformanceCheck,
    RetrainPolicyConfig,
    evaluate_retrain_policy,
)

AS_OF = datetime(2026, 12, 8, 0, 0, tzinfo=timezone.utc)


def _check(days_ago: int, mae: float | None) -> PerformanceCheck:
    return PerformanceCheck(AS_OF - timedelta(days=days_ago), mae)


def test_retrain_triggers_after_two_consecutive_degraded_daily_checks():
    decision = evaluate_retrain_policy(
        [_check(1, 3.1), _check(0, 3.2)],
        reference_mae=2.0,
        drift_share=0.2,
    )

    assert decision.should_retrain is True
    assert decision.performance_degraded is True
    assert decision.drift_detected is False
    assert decision.threshold_mae == 3.0
    assert decision.consecutive_degraded_checks == 2
    assert decision.reason == "performance_degradation_triggered"


def test_drift_without_degraded_mae_is_diagnostic_not_a_retrain_trigger():
    decision = evaluate_retrain_policy(
        [_check(1, 2.5), _check(0, 2.7)],
        reference_mae=2.0,
        drift_share=0.8,
    )

    assert decision.drift_detected is True
    assert decision.should_retrain is False
    assert decision.reason == "drift_without_performance_degradation"


def test_absolute_threshold_floor_is_strict():
    config = RetrainPolicyConfig(threshold_ratio=1.5, threshold_abs_pp=1.0)
    decision = evaluate_retrain_policy(
        [_check(1, 1.2), _check(0, 1.2)],
        reference_mae=0.2,
        config=config,
    )

    assert decision.threshold_mae == pytest.approx(1.2)
    assert decision.performance_degraded is False
    assert decision.should_retrain is False


def test_missing_daily_check_breaks_the_consecutive_sequence():
    decision = evaluate_retrain_policy(
        [_check(2, 3.1), _check(0, 3.2)],
        reference_mae=2.0,
    )

    assert decision.consecutive_degraded_checks == 1
    assert decision.should_retrain is False
    assert decision.reason == "awaiting_consecutive_checks"


def test_promotion_cooldown_and_max_attempts_block_retraining():
    checks = [_check(1, 3.1), _check(0, 3.2)]
    cooling_down = evaluate_retrain_policy(
        checks,
        reference_mae=2.0,
        last_promotion_at=AS_OF - timedelta(days=1),
    )
    exhausted = evaluate_retrain_policy(
        checks,
        reference_mae=2.0,
        attempts_in_degraded_period=7,
    )

    assert cooling_down.reason == "promotion_cooldown"
    assert cooling_down.should_retrain is False
    assert exhausted.reason == "max_attempts_reached"
    assert exhausted.should_retrain is False


def test_policy_config_loads_project_params():
    config = RetrainPolicyConfig.from_params(
        {
            "monitoring": {"drift_share_warn": 0.6},
            "retrain": {
                "check_every": "1d",
                "threshold_ratio": 1.7,
                "threshold_abs_pp": 0.8,
                "consecutive_checks": 3,
                "cooldown_days": 4,
                "max_attempts": 5,
            },
        }
    )

    assert config.check_interval == timedelta(days=1)
    assert config.threshold_ratio == 1.7
    assert config.drift_share_warn == 0.6
    assert config.consecutive_checks == 3
