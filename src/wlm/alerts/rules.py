from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_POLICY_PATH = Path.cwd() / "config" / "alerts.yaml"


@dataclass(frozen=True)
class AlertCandidate:
    alert_type: str
    severity: str
    message: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class AlertPolicy:
    tank_capacity_l: float
    thresholds: dict[str, float]
    cooldowns_hours: dict[str, float]

    @classmethod
    def load(cls, path: Path = DEFAULT_POLICY_PATH) -> AlertPolicy:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Alert policy at {path} must be a YAML mapping.")
        thresholds = raw.get("thresholds")
        cooldowns = raw.get("cooldowns_hours")
        capacity = raw.get("tank_capacity_l")
        if not isinstance(thresholds, dict) or not isinstance(cooldowns, dict):
            raise ValueError("Alert policy must define thresholds and cooldowns_hours mappings.")
        if not isinstance(capacity, (int, float)) or capacity <= 0:
            raise ValueError("Alert policy tank_capacity_l must be a positive number.")
        required_thresholds = {
            "level_warning_pct",
            "level_warning_rearm_pct",
            "level_critical_pct",
            "level_critical_rearm_pct",
            "predicted_warning_hours",
            "predicted_critical_hours",
            "autonomy_low_hours",
            "autonomy_rearm_hours",
            "autonomy_rearm_level_pct",
            "pump_no_flow_confirmation_steps",
            "leak_confirmation_steps",
            "sensor_spikes_per_hour",
        }
        missing = required_thresholds - thresholds.keys()
        if missing:
            raise ValueError(f"Alert policy is missing thresholds: {sorted(missing)}")
        return cls(
            tank_capacity_l=float(capacity),
            thresholds={key: float(value) for key, value in thresholds.items()},
            cooldowns_hours={key: float(value) for key, value in cooldowns.items()},
        )


@dataclass(frozen=True)
class AlertSignal:
    device_id: str
    level_pct: float
    volume_l: float
    autonomy_profile_h: float
    forecast_eta_h: float | None
    forecast_6h_pct: float
    forecast_24h_pct: float
    low_confidence: bool
    diagnoses: tuple[str, ...]
    autonomy_current_rate_h: float | None = None
    recurring_low: bool = False
    failed_pump_attempts: int | None = None
    normal_streak_hours: float = 0.0
    healthy_sensor_streak_hours: float = 0.0
    safe_forecast_streak: int = 0
    refill_recovered: bool = False
    offline: bool | None = None
    sensor_spikes_1h: int = 0

    def has_pump_no_flow(self, confirmation: int) -> bool:
        if self.failed_pump_attempts is not None:
            return confirmation > 0 and self.failed_pump_attempts >= confirmation
        return (
            confirmation > 0
            and len(self.diagnoses) >= confirmation
            and all(diagnosis == "pump_no_flow" for diagnosis in self.diagnoses[:confirmation])
        )


def recurring_warning(device_id: str) -> AlertCandidate:
    """Direct crossing risk has a time window, independent of the level forecasts."""
    return AlertCandidate(
        "LEVEL_LOW_PREDICTED",
        "warning",
        "Repeated critical lows and sustained pump activity suggest another crossing "
        "in the next 6–12 hours. Check demand and supply.",
        {"device_id": device_id, "basis": "recurring_demand", "window_hours": [6, 12]},
    )


def evaluate_alerts(signal: AlertSignal, policy: AlertPolicy) -> list[AlertCandidate]:
    t = policy.thresholds
    candidates: list[AlertCandidate] = []
    level = signal.level_pct
    pump_no_flow = signal.has_pump_no_flow(int(t["pump_no_flow_confirmation_steps"]))
    critical = t["level_critical_pct"]
    warning = t["level_warning_pct"]

    if level <= critical:
        candidates.append(
            _candidate(
                "LEVEL_CRITICAL",
                "critical",
                signal,
                (
                    f"Level {level:.1f}% ({signal.volume_l:.0f} L) is at or below "
                    f"the critical {critical:.0f}%."
                ),
                {"level_pct": level, "volume_l": signal.volume_l, "threshold_pct": critical},
            )
        )
    elif level <= warning:
        candidates.append(
            _candidate(
                "LEVEL_WARNING",
                "warning",
                signal,
                (
                    f"Level {level:.1f}% ({signal.volume_l:.0f} L) is at or below "
                    f"the warning {warning:.0f}%."
                ),
                {"level_pct": level, "volume_l": signal.volume_l, "threshold_pct": warning},
            )
        )

    eta = signal.forecast_eta_h
    if not signal.low_confidence and eta is not None and 0 < eta <= t["predicted_warning_hours"]:
        eta_text = "less than 0.1 h" if eta < 0.1 else f"about {eta:.1f} h"
        severity = "critical" if eta <= t["predicted_critical_hours"] else "warning"
        candidates.append(
            _candidate(
                "LEVEL_LOW_PREDICTED",
                severity,
                signal,
                (
                    f"Forecast reaches the critical level in {eta_text} "
                    f"({signal.forecast_6h_pct:.1f}% at 6 h; "
                    f"{signal.forecast_24h_pct:.1f}% at 24 h)."
                ),
                {
                    "eta_h": eta,
                    "forecast_6h_pct": signal.forecast_6h_pct,
                    "forecast_24h_pct": signal.forecast_24h_pct,
                },
            )
        )

    elif signal.recurring_low and not signal.low_confidence and level > critical:
        candidates.append(recurring_warning(signal.device_id))

    profile_autonomy_low = signal.autonomy_profile_h <= t["autonomy_low_hours"] and (
        pump_no_flow or level <= warning
    )
    if profile_autonomy_low:
        message = (
            f"No-refill autonomy is about {signal.autonomy_profile_h:.1f} h; "
            "the pump is ineffective or the tank is already at warning level."
        )
        candidates.append(
            _candidate(
                "AUTONOMY_LOW",
                "critical",
                signal,
                message,
                {
                    "autonomy_profile_h": signal.autonomy_profile_h,
                    "autonomy_current_rate_h": signal.autonomy_current_rate_h,
                    "pump_no_flow": pump_no_flow,
                    "level_pct": level,
                },
            )
        )

    if pump_no_flow:
        candidates.append(
            _candidate(
                "PUMP_NO_FLOW",
                "warning",
                signal,
                "Repeated pump operation failed to raise the water level.",
                {"diagnosis": "pump_no_flow"},
            )
        )

    diagnosis = signal.diagnoses[0] if signal.diagnoses else "normal"
    if signal.diagnoses[:3].count("leak_suspected") >= int(t["leak_confirmation_steps"]):
        candidates.append(
            _candidate(
                "ANOMALY_LEAK",
                "critical",
                signal,
                "Leak-like consumption was diagnosed in multiple recent inference steps.",
                {"diagnoses": list(signal.diagnoses[:3])},
            )
        )
    if diagnosis == "unexpected_consumption":
        candidates.append(
            _candidate(
                "ANOMALY_CONSUMPTION",
                "warning",
                signal,
                "Unexpected consumption was diagnosed.",
                {"diagnosis": diagnosis},
            )
        )

    sensor_alerts = {
        "sensor_frozen": ("SENSOR_FROZEN", "Distance readings appear frozen."),
        "sensor_blocked": ("SENSOR_BLOCKED", "The sensor appears blocked."),
        "sensor_invalid": ("SENSOR_INVALID", "Sensor telemetry is invalid or incomplete."),
    }
    if diagnosis in sensor_alerts:
        alert_type, message = sensor_alerts[diagnosis]
        candidates.append(
            _candidate(alert_type, "warning", signal, message, {"diagnosis": diagnosis})
        )

    if signal.sensor_spikes_1h >= int(t["sensor_spikes_per_hour"]):
        candidates.append(
            _candidate(
                "SENSOR_SPIKE",
                "info",
                signal,
                f"Detected {signal.sensor_spikes_1h} sensor spikes in the last hour.",
                {"spikes_1h": signal.sensor_spikes_1h},
            )
        )

    if signal.offline:
        candidates.append(
            _candidate(
                "DEVICE_OFFLINE",
                "warning",
                signal,
                "No live telemetry has been received for more than five minutes.",
                {},
            )
        )
    return candidates


def rearmed_alert_types(signal: AlertSignal, policy: AlertPolicy) -> set[str]:
    t = policy.thresholds
    rearmed: set[str] = set()
    if (
        signal.level_pct >= t["level_warning_rearm_pct"]
        or signal.level_pct <= t["level_critical_pct"]
    ):
        rearmed.add("LEVEL_WARNING")
    if signal.level_pct >= t["level_critical_rearm_pct"]:
        rearmed.add("LEVEL_CRITICAL")
    if signal.safe_forecast_streak >= 2 and not signal.recurring_low:
        rearmed.add("LEVEL_LOW_PREDICTED")
    if (
        signal.autonomy_profile_h > t["autonomy_rearm_hours"]
        and signal.level_pct >= t["autonomy_rearm_level_pct"]
        and not signal.has_pump_no_flow(int(t["pump_no_flow_confirmation_steps"]))
    ):
        rearmed.add("AUTONOMY_LOW")
    if signal.refill_recovered:
        rearmed.add("PUMP_NO_FLOW")
    if signal.normal_streak_hours >= 6:
        rearmed.add("ANOMALY_LEAK")
    if signal.normal_streak_hours >= 3:
        rearmed.add("ANOMALY_CONSUMPTION")
    if signal.healthy_sensor_streak_hours >= 1:
        rearmed.update({"SENSOR_FROZEN", "SENSOR_BLOCKED", "SENSOR_INVALID"})
    if signal.sensor_spikes_1h < int(t["sensor_spikes_per_hour"]):
        rearmed.add("SENSOR_SPIKE")
    if signal.offline is False:
        rearmed.add("DEVICE_OFFLINE")
    return rearmed


def _candidate(
    alert_type: str,
    severity: str,
    signal: AlertSignal,
    message: str,
    payload: dict[str, Any],
) -> AlertCandidate:
    return AlertCandidate(
        alert_type=alert_type,
        severity=severity,
        message=message,
        payload={"device_id": signal.device_id, **payload},
    )
