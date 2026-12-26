"""Regression tests for the history and data quality used to issue a warning."""

import json

import httpx
import numpy as np
import pandas as pd

from wlm.alerts.engine import format_alert_message
from wlm.alerts.rules import AlertPolicy, AlertSignal, evaluate_alerts
from wlm.alerts.telegram import TelegramConfig, TelegramSender
from wlm.features.recurrence import recurring_low
from wlm.features.telemetry import raw_diagnostics
from wlm.models.refill import RefillForecast
from wlm.tank import load_tank_config


def test_weekly_demand_needs_two_prior_days_and_an_active_pump():
    t = pd.Timestamp("2026-07-10T00:00Z")
    raw = pd.DataFrame(
        dict(
            ts=pd.date_range(t - pd.Timedelta(days=8), t + pd.Timedelta(days=2), freq="15min"),
            level_pct=70.0,
            pump_on=True,
            sensor_ok=True,
        )
    )
    raw.loc[(raw.ts.dt.hour == 8) & raw.ts.dt.day.isin([9, 10, 11]), "level_pct"] = 14
    assert not recurring_low(raw, [t], 15)[0]
    raw.loc[(raw.ts.dt.hour == 8) & (raw.ts.dt.day == 8), "level_pct"] = 14
    assert recurring_low(raw, [t], 15)[0]
    assert recurring_low(raw.loc[raw.ts <= t], [t], 15)[0]
    assert not recurring_low(raw.assign(pump_on=False), [t], 15)[0]


def test_pump_no_flow_counts_distinct_attempts_and_resets_on_recovery():
    raw = pd.DataFrame(
        dict(
            ts=pd.date_range("2026-01-01", periods=70, tz="UTC", freq="min"),
            distance_cm=120.0,
            level_pct=30.0,
            pump_on=False,
            sensor_ok=True,
        )
    )
    raw.loc[2:11, "pump_on"] = True
    raw.loc[24:33, "pump_on"] = True
    raw.loc[48:59, "pump_on"] = True
    raw.loc[52:, "level_pct"] = 41.0
    times = raw.ts.iloc[[10, 12, 20, 33, 34, 45, 52, 65]]
    series = raw_diagnostics(raw, times).failed_pump_attempts
    assert series.tolist() == [0, 1, 1, 1, 2, 2, 0, 0]
    assert (
        raw_diagnostics(raw.iloc[:35], times.iloc[:5]).failed_pump_attempts.tolist()
        == series.iloc[:5].tolist()
    )


def test_refill_stall_requires_observed_pump_duty():
    model = RefillForecast(
        (None, None),
        ["level", "pump_frac_6h", "rise_during_pump_6h", "expected_outflow_next6h_L"],
        "6h",
        load_tank_config(),
    )
    x = np.array([[30, 0.001, 0, 50], [30, 0.05, 0, 50], [30, 0.05, 8, 50]])
    groups, paths = model.scenarios(x, [x[:, 0], x[:, 0]])
    assert groups.tolist() == [2, 0, 2]
    assert np.all((paths >= 0) & (paths <= 100))


def test_required_alerts_through_in_memory_telegram_transport():
    policy = AlertPolicy.load()
    calls = []

    def receive(request):
        calls.append(json.loads(request.content)["text"])
        return httpx.Response(200, json={"ok": True, "result": {"message_id": len(calls)}})

    with httpx.Client(transport=httpx.MockTransport(receive)) as client:
        sender = TelegramSender(
            TelegramConfig("test", "test", True), client=client, sleep=lambda _: None
        )
        for expected, override in {
            "LEVEL_CRITICAL": {"level_pct": 12},
            "LEVEL_LOW_PREDICTED": {"recurring_low": True},
            "ANOMALY_LEAK": {"diagnoses": ("leak_suspected",) * 2},
            "SENSOR_FROZEN": {"diagnoses": ("sensor_frozen",), "low_confidence": True},
            "PUMP_NO_FLOW": {"failed_pump_attempts": 2},
        }.items():
            kwargs = dict(
                device_id="tank-01",
                level_pct=50,
                volume_l=589,
                forecast_eta_h=None,
                forecast_6h_pct=45,
                forecast_24h_pct=50,
                autonomy_profile_h=30,
                low_confidence=False,
                diagnoses=("normal",),
            )
            signal = AlertSignal(**(kwargs | override))
            (candidate,) = evaluate_alerts(signal, policy)
            assert candidate.alert_type == expected
            message = format_alert_message(
                expected, candidate.severity, signal.device_id, candidate.message
            )
            assert sender.send_message(message) == len(calls)
            assert calls[-1] == message
    assert len(set(calls)) == 5


def test_pump_no_flow_uses_live_sample_spacing():
    raw = pd.DataFrame(
        {
            "ts": pd.date_range("2026-01-01T00:00Z", periods=123, freq="5s"),
            "distance_cm": 120.0,
            "level_pct": 30.0,
            "pump_on": True,
            "sensor_ok": True,
            "source": "wokwi",
        }
    )
    target = raw.ts.iloc[[120]]
    assert raw_diagnostics(raw, target).failed_pump_attempts.tolist() == [1]
    # A 20-second gap is short for replay and too long to confirm live pump activity.
    gapped = raw.drop(index=[40, 41, 42])
    assert raw_diagnostics(gapped, target).failed_pump_attempts.tolist() == [0]
    assert raw_diagnostics(
        gapped.assign(source="replay"), target
    ).failed_pump_attempts.tolist() == [1]


def test_warmup_rejects_isolated_spikes_but_accepts_corroborated_troughs():
    origin = pd.Timestamp("2026-07-08T00:00Z")
    times = pd.date_range(origin - pd.Timedelta(days=7), origin, freq="15min")
    raw = pd.DataFrame(dict(ts=times, level_pct=70.0, pump_on=True, sensor_ok=True))
    troughs = (times.day >= 6) & (times.hour == 8) & (times.minute == 0)
    raw.loc[troughs, "level_pct"] = 14
    assert not recurring_low(raw, [origin], 15)[0]
    raw.loc[raw.index[troughs] - 1, "level_pct"] = 15.2
    assert recurring_low(raw, [origin], 15)[0]
    raw.loc[raw.index[troughs] - 1, "sensor_ok"] = False
    assert not recurring_low(raw, [origin], 15)[0]
