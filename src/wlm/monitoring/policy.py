from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone


@dataclass(frozen=True)
class PerformanceCheck:
    checked_at: datetime
    mae_6h_rolling: float | None


@dataclass(frozen=True)
class RetrainPolicyConfig:
    threshold_ratio: float = 1.5
    threshold_abs_pp: float = 1.0
    consecutive_checks: int = 2
    check_interval: timedelta = timedelta(days=1)
    cooldown_days: int = 3
    max_attempts: int = 7
    drift_share_warn: float = 0.5

    def __post_init__(self) -> None:
        if not math.isfinite(self.threshold_ratio) or self.threshold_ratio <= 0:
            raise ValueError("threshold_ratio must be finite and greater than zero.")
        if not math.isfinite(self.threshold_abs_pp) or self.threshold_abs_pp < 0:
            raise ValueError("threshold_abs_pp must be finite and non-negative.")
        if self.consecutive_checks < 1:
            raise ValueError("consecutive_checks must be at least one.")
        if self.check_interval.total_seconds() <= 0:
            raise ValueError("check_interval must be greater than zero.")
        if self.cooldown_days < 0:
            raise ValueError("cooldown_days must be non-negative.")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least one.")
        if not math.isfinite(self.drift_share_warn) or not 0 <= self.drift_share_warn <= 1:
            raise ValueError("drift_share_warn must be between zero and one.")

    @classmethod
    def from_params(cls, params: Mapping[str, object]) -> RetrainPolicyConfig:
        monitoring = params.get("monitoring", {})
        retrain = params.get("retrain", {})
        if not isinstance(monitoring, Mapping) or not isinstance(retrain, Mapping):
            raise ValueError("monitoring and retrain parameters must be mappings.")

        from pandas import Timedelta

        try:
            interval_text = str(retrain.get("check_every", "1d")).strip()
            if interval_text.lower().endswith("d"):
                interval_text = interval_text[:-1] + "D"
            check_interval = Timedelta(interval_text).to_pytimedelta()
        except (TypeError, ValueError) as exc:
            raise ValueError("retrain.check_every must be a valid time duration.") from exc

        return cls(
            threshold_ratio=float(retrain.get("threshold_ratio", 1.5)),
            threshold_abs_pp=float(retrain.get("threshold_abs_pp", 1.0)),
            consecutive_checks=int(retrain.get("consecutive_checks", 2)),
            check_interval=check_interval,
            cooldown_days=int(retrain.get("cooldown_days", 3)),
            max_attempts=int(retrain.get("max_attempts", 7)),
            drift_share_warn=float(monitoring.get("drift_share_warn", 0.5)),
        )


@dataclass(frozen=True)
class RetrainDecision:
    should_retrain: bool
    performance_degraded: bool
    drift_detected: bool
    threshold_mae: float
    consecutive_degraded_checks: int
    reason: str


def _as_utc(value: datetime) -> datetime:
    if not isinstance(value, datetime):
        raise ValueError("Policy timestamps must be datetime values.")
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def evaluate_retrain_policy(
    checks: Sequence[PerformanceCheck],
    *,
    reference_mae: float,
    drift_share: float | None = None,
    attempts_in_degraded_period: int = 0,
    last_promotion_at: datetime | None = None,
    config: RetrainPolicyConfig = RetrainPolicyConfig(),
) -> RetrainDecision:
    """Evaluate the performance trigger, drift signal, cooldown, and attempt limit."""
    if not math.isfinite(reference_mae) or reference_mae <= 0:
        raise ValueError("reference_mae must be finite and greater than zero.")
    if attempts_in_degraded_period < 0:
        raise ValueError("attempts_in_degraded_period must be non-negative.")
    if drift_share is not None and (not math.isfinite(drift_share) or not 0 <= drift_share <= 1):
        raise ValueError("drift_share must be between zero and one.")
    if not checks:
        raise ValueError("At least one performance check is required.")

    normalized_checks = []
    for check in checks:
        if not isinstance(check, PerformanceCheck):
            raise ValueError("checks must contain PerformanceCheck values.")
        checked_at = _as_utc(check.checked_at)
        mae = check.mae_6h_rolling
        if mae is not None and (not math.isfinite(mae) or mae < 0):
            raise ValueError("MAE values must be finite and non-negative.")
        normalized_checks.append((checked_at, mae))
    normalized_checks.sort(key=lambda item: item[0])
    timestamps = [item[0] for item in normalized_checks]
    if len(timestamps) != len(set(timestamps)):
        raise ValueError("Performance checks must have unique timestamps.")

    threshold_mae = max(
        config.threshold_ratio * reference_mae,
        reference_mae + config.threshold_abs_pp,
    )
    latest_time, latest_mae = normalized_checks[-1]
    performance_degraded = latest_mae is not None and latest_mae > threshold_mae
    drift_detected = drift_share is not None and drift_share >= config.drift_share_warn

    consecutive_degraded = 0
    if performance_degraded:
        consecutive_degraded = 1
        expected_time = latest_time
        for checked_at, mae in reversed(normalized_checks[:-1]):
            expected_time -= config.check_interval
            if checked_at != expected_time or mae is None or mae <= threshold_mae:
                break
            consecutive_degraded += 1

    if latest_mae is None:
        reason = "insufficient_mae_samples"
    elif not performance_degraded:
        reason = (
            "drift_without_performance_degradation" if drift_detected else "performance_healthy"
        )
    elif consecutive_degraded < config.consecutive_checks:
        reason = "awaiting_consecutive_checks"
    elif last_promotion_at is not None and latest_time < (
        _as_utc(last_promotion_at) + timedelta(days=config.cooldown_days)
    ):
        reason = "promotion_cooldown"
    elif attempts_in_degraded_period >= config.max_attempts:
        reason = "max_attempts_reached"
    else:
        reason = "performance_degradation_triggered"

    return RetrainDecision(
        should_retrain=reason == "performance_degradation_triggered",
        performance_degraded=performance_degraded,
        drift_detected=drift_detected,
        threshold_mae=threshold_mae,
        consecutive_degraded_checks=consecutive_degraded,
        reason=reason,
    )
