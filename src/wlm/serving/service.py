"""Core inference service executing feature pipeline and model scoring (PROJECT_GUIDE.md §17.4)."""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from wlm.features.anomaly import build_anomaly_features, compute_raw_window_stats
from wlm.features.forecasting import build_forecasting_features
from wlm.features.grid import resample_to_grid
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
        """Apply the same device and time boundaries to both inference endpoints."""
        raw = raw_telemetry
        if raw is None:
            raw = fetch_recent_telemetry(device_id, as_of=as_of, settings=self.settings)
        if not raw.empty:
            mask = raw["device_id"].eq(device_id)
            if as_of is not None:
                # Right-edge bins ending after the request are incomplete.
                cutoff = pd.to_datetime(as_of, utc=True).floor("15min")
                mask &= pd.to_datetime(raw["ts"], utc=True).le(cutoff)
            raw = raw.loc[mask]
        if len(raw) < 50:
            raise ValueError(
                f"Insufficient telemetry for device {device_id} "
                f"(found {len(raw)} rows, minimum 50 required)"
            )
        return raw, resample_to_grid(raw)

    def generate_forecast(
        self,
        device_id: str,
        as_of: datetime | None = None,
        *,
        raw_telemetry: pd.DataFrame | None = None,
    ) -> ForecastResponse:
        """Produce 6h and 24h forecasts, autonomy estimates, and data quality flags."""
        models = self.registry.get_container()

        # 1. Fetch raw telemetry
        raw, grid = self._telemetry_grid(device_id, as_of, raw_telemetry)
        latest_grid_row = grid.iloc[-1]
        t_as_of = pd.to_datetime(latest_grid_row["time"], utc=True)
        level_now = float(latest_grid_row["level"])
        vol_now = float(latest_grid_row["volume_l"])
        valid_frac = float(latest_grid_row.get("valid_frac", 1.0))

        # 3. Build forecasting features using the champion's consumption profile
        features_df = build_forecasting_features(grid, profile=models.forecast_6h.profile)
        latest_feat_row = features_df.iloc[[-1]]

        # 4. Generate 6h and 24h predictions
        pred_6h = float(models.forecast_6h.predict(latest_feat_row)[0])
        pred_24h = float(models.forecast_24h.predict(latest_feat_row)[0])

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
        outflow_1h = float(latest_feat_row.get("outflow_lph_1h", pd.Series([18.0])).iloc[0])
        autonomy = compute_all_autonomy(
            level_now=level_now,
            volume_l_now=vol_now,
            as_of=t_as_of,
            recent_outflow_lph=outflow_1h,
            f6=pred_6h,
            f24=pred_24h,
            profile=models.forecast_6h.profile,
            critical_pct=15.0,
        )

        autonomy_info = AutonomyInfo(
            rate_h=round(autonomy.a1_current_rate_hours, 1),
            profile_h=round(autonomy.a2_profile_hours, 1),
            forecast_eta_h=round(autonomy.a3_forecast_eta_hours, 1)
            if autonomy.a3_forecast_eta_hours is not None
            else None,
            critical_pct=15.0,
        )

        # 6. Assess data quality & faults
        # Sensor rules rely on raw distance and validity statistics absent from
        # the forecasting model. Only the issue-time window is needed here.
        sensor_inputs = compute_raw_window_stats(raw, [t_as_of]).iloc[0].to_dict()
        sensor_inputs.update(
            level=level_now, pump_frac_1h=float(latest_feat_row["pump_frac_1h"].iloc[0])
        )
        diag = diagnose_row(sensor_inputs)
        sensor_fault = diag if diag.startswith("sensor_") else None
        low_confidence = valid_frac < 0.8 or sensor_fault is not None

        dq_info = DataQualityInfo(
            valid_frac_1h=round(float(latest_feat_row["valid_frac_1h"].iloc[0]), 2),
            sensor_fault=sensor_fault,
            low_confidence=low_confidence,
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

        anom_features = build_anomaly_features(grid, raw=raw, profile=models.anomaly.profile)
        latest_step = anom_features.iloc[[-1]]

        score_dict = models.anomaly.score_step(latest_step)
        rule_diagnosis = diagnose_row(latest_step.iloc[0])

        # If rules diagnose a specific failure, mark anomaly as true
        is_anomaly = score_dict["is_anomaly"] or (rule_diagnosis != "normal")

        # Feature highlights for response
        row0 = latest_step.iloc[0]
        feature_highlights = {
            "net_rate_pph_1h": round(float(row0.get("net_rate_pph_1h", 0.0)), 2),
            "dist_std_1h": round(float(row0.get("dist_std_1h", 0.0)), 2),
            "outflow_lph_1h": round(float(row0.get("outflow_lph_1h", 0.0)), 1),
        }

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
