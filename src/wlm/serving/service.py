"""Core inference service executing feature pipeline and model scoring (PROJECT_GUIDE.md §17.4)."""

from __future__ import annotations

import logging
from datetime import datetime

import numpy as np
import pandas as pd

from wlm.alerts.rules import AlertPolicy
from wlm.features.anomaly import build_anomaly_features
from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
from wlm.features.recurrence import recurring_low
from wlm.models.autonomy import compute_all_autonomy
from wlm.models.rules import diagnose_row
from wlm.serving.deps import Settings, fetch_recent_telemetry, get_settings
from wlm.serving.registry import ModelRegistryService, get_registry_service
from wlm.serving.schemas import (
    AnomalyResponse,
    AutonomyInfo,
    DataQualityInfo,
    ForecastItem,
    ForecastResponse,
)

logger = logging.getLogger(__name__)


class SensorFault(ValueError):
    """Forecast refused while sensor data are unreliable."""

    def __init__(self, quality: DataQualityInfo):
        self.quality = quality
        super().__init__("Forecast refused due to unreliable sensor data.")


class HistoryRequired(ValueError):
    """Refuse model inference but retain any independent telemetry risk signal."""

    def __init__(self, risk: bool):
        super().__init__("Insufficient telemetry. Eight days of history required.")
        self.risk = risk


class MissingBucket(ValueError):
    """No observations exist in the requested completed interval."""


def _completed_window(raw, device_id, as_of):
    if raw.empty:
        raise LookupError(f"No telemetry for {device_id}")
    raw = raw.loc[raw.device_id.eq(device_id)].copy()
    if raw.empty:
        raise LookupError(f"No telemetry for {device_id}")
    raw["ts"] = pd.to_datetime(raw.ts, utc=True, format="mixed")
    end = (pd.to_datetime(as_of, utc=True) if as_of else raw.ts.max()).floor("15min")
    start = end - pd.Timedelta(days=8)
    raw = raw.loc[raw.ts.between(start, end)].sort_values("ts")
    if raw.empty or len(raw) < 50 or raw.ts.iloc[0] >= start + pd.Timedelta(minutes=15):
        risk = False
        if not raw.empty and raw.ts.iloc[0] <= end - pd.Timedelta(days=7):
            critical = AlertPolicy.load().thresholds["level_critical_pct"]
            if recurring_low(raw, [end], critical)[0]:
                live = "source" in raw and raw.source.iloc[-1] == "wokwi"
                grid = resample_to_grid(raw, source_interval="5s" if live else "1min")
                health = build_anomaly_features(grid.tail(5), raw=raw, include_drain=False).iloc[-1]
                risk = bool(
                    grid.time.iloc[-1] == end
                    and health.invalid_frac_1h <= 0.2
                    and not diagnose_row(health).startswith("sensor_")
                    and raw.sensor_ok.iloc[-1]
                    and raw.level_pct.iloc[-1] > critical
                )
        raise HistoryRequired(risk)
    live = "source" in raw and raw.source.iloc[-1] == "wokwi"
    grid = resample_to_grid(raw, source_interval="5s" if live else "1min")
    if grid.time.iloc[-1] != end or not grid.message_count.iloc[-1]:
        raise MissingBucket("No measurements in the requested completed bucket.")
    return raw, grid


class InferenceService:
    """Orchestrates telemetry extraction, feature creation, and model inference."""

    def __init__(
        self,
        registry_service: ModelRegistryService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.registry = registry_service or get_registry_service()
        self.settings = settings or get_settings()

    def _telemetry_grid(
        self, device_id: str, as_of: datetime | None, raw_telemetry: pd.DataFrame | None
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Apply the same device, time and history boundaries to both endpoints."""
        raw = raw_telemetry
        if raw is None:
            raw = fetch_recent_telemetry(device_id, as_of=as_of, settings=self.settings)
        return _completed_window(raw, device_id, as_of)

    def generate_forecast(
        self,
        device_id: str,
        as_of: datetime | None = None,
        *,
        raw_telemetry: pd.DataFrame | None = None,
    ) -> ForecastResponse:
        """Produce 6h and 24h forecasts, autonomy estimates, and data quality flags."""
        models = self.registry.get_container()

        raw, grid = self._telemetry_grid(device_id, as_of, raw_telemetry)
        latest_grid_row = grid.iloc[-1]
        t_as_of = pd.to_datetime(latest_grid_row["time"], utc=True)
        level_now = float(latest_grid_row["level"])
        vol_now = float(latest_grid_row["volume_l"])

        # Assess data quality & faults
        health = build_anomaly_features(grid.tail(5), raw=raw, include_drain=False)
        diag = diagnose_row(health.iloc[-1])
        valid_frac = 1.0 - float(health.iloc[-1]["invalid_frac_1h"])
        sensor_fault = diag if diag.startswith("sensor_") else None
        low_confidence = (
            valid_frac < 0.8 or latest_grid_row["valid_frac"] < 0.8 or sensor_fault is not None
        )

        dq_info = DataQualityInfo(
            valid_frac_1h=round(valid_frac, 2),
            sensor_fault=sensor_fault,
            low_confidence=low_confidence,
        )

        if valid_frac < 0.5 or sensor_fault or not np.isfinite(level_now):
            dq_info.low_confidence = True
            raise SensorFault(dq_info)

        # 3. Build forecasting features using the champion's consumption profile
        features_df = build_forecasting_features(grid, profile=models.forecast_6h.profile)
        latest_feat_row = features_df.iloc[[-1]]

        # 4. Generate 6h and 24h predictions
        pred_6h = float(models.forecast_6h.predict(latest_feat_row)[0])
        features_24h = (
            features_df
            if models.forecast_6h.profile.equals(models.forecast_24h.profile)
            else build_forecasting_features(grid, profile=models.forecast_24h.profile)
        )
        pred_24h = float(models.forecast_24h.predict(features_24h.tail(1))[0])

        t_6h = t_as_of + pd.Timedelta(hours=6)
        t_24h = t_as_of + pd.Timedelta(hours=24)

        forecast_items = [
            ForecastItem(
                horizon_h=6,
                target_time=t_6h.to_pydatetime(),
                pred_level_pct=round(pred_6h, 1),
                model=models.forecast_6h.model_name,
                version=models.forecast_6h.version,
            ),
            ForecastItem(
                horizon_h=24,
                target_time=t_24h.to_pydatetime(),
                pred_level_pct=round(pred_24h, 1),
                model=models.forecast_24h.model_name,
                version=models.forecast_24h.version,
            ),
        ]

        # 5. Compute autonomy
        rate = float(features_df.outflow_lph.tail(24).median())
        critical = AlertPolicy.load().thresholds["level_critical_pct"]
        autonomy = compute_all_autonomy(
            level_now=level_now,
            volume_l_now=vol_now,
            as_of=t_as_of,
            recent_outflow_lph=rate,
            f6=pred_6h,
            f24=pred_24h,
            profile=models.forecast_6h.profile,
            critical_pct=critical,
        )

        autonomy_info = AutonomyInfo(
            recurring_low=bool(recurring_low(raw, [t_as_of], critical)[0]),
            rate_h=round(autonomy.a1_current_rate_hours, 1),
            profile_h=round(autonomy.a2_profile_hours, 1),
            # Alert decisions distinguish imminent crossings from an already critical level.
            forecast_eta_h=autonomy.a3_forecast_eta_hours,
            critical_pct=critical,
        )

        return ForecastResponse(
            device_id=device_id,
            as_of=t_as_of.to_pydatetime(),
            level_now_pct=round(level_now, 1),
            forecasts=forecast_items,
            autonomy=autonomy_info,
            data_quality=dq_info,
        )

    def generate_anomaly(
        self,
        device_id: str,
        as_of: datetime | None = None,
        *,
        raw_telemetry: pd.DataFrame | None = None,
    ) -> AnomalyResponse:
        """Produce anomaly score, decision, and rule-based failure diagnosis."""
        models = self.registry.get_container()

        raw, grid = self._telemetry_grid(device_id, as_of, raw_telemetry)
        latest_grid_row = grid.iloc[-1]
        t_as_of = pd.to_datetime(latest_grid_row["time"], utc=True)

        anom_features = build_anomaly_features(
            grid.tail(196), raw=raw, profile=models.anomaly.profile
        )
        latest_step = anom_features.iloc[[-1]]

        score_dict = models.anomaly.score_step(anom_features.tail(3))
        rule_diagnosis = diagnose_row(latest_step.iloc[0], bool(score_dict["is_anomaly"]))

        # If rules diagnose a specific failure, mark anomaly as true
        is_anomaly = score_dict["is_anomaly"] or (rule_diagnosis != "normal")

        # Feature highlights for response
        row0 = latest_step.iloc[0]
        feature_highlights = {
            "failed_pump_attempts": int(row0.failed_pump_attempts),
            "spikes_1h": int(row0.spikes_1h),
            "net_rate_pph_1h": round(float(row0.d_level_1h), 2),
            "dist_std_1h": round(float(row0.get("dist_std_1h", 0.0)), 2),
            "outflow_lph_1h": round(float(row0.get("outflow_lph_1h", 0.0)), 1),
        }

        feature_highlights = {k: v for k, v in feature_highlights.items() if np.isfinite(v)}
        return AnomalyResponse(
            device_id=device_id,
            as_of=t_as_of.to_pydatetime(),
            anomaly_score=score_dict["anomaly_score"],
            threshold=score_dict["threshold"],
            is_anomaly=is_anomaly,
            diagnosis=rule_diagnosis,
            features=feature_highlights,
            model=models.anomaly.model_name,
            version=models.anomaly.version,
        )
