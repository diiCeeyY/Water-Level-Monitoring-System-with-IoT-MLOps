CREATE OR REPLACE VIEW forecast_errors AS
SELECT f.device_id, f.horizon_h, f.made_at, f.target_time, f.model_version,
       f.pred_level_pct, a.level_actual,
       f.pred_level_pct - a.level_actual      AS error,
       abs(f.pred_level_pct - a.level_actual) AS abs_error
FROM forecasts f
JOIN LATERAL (
  SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY m.level_pct) AS level_actual
  FROM measurements m
  WHERE m.device_id = f.device_id AND m.sensor_ok
    AND m.time > f.target_time - INTERVAL '15 minutes'
    AND m.time <= f.target_time
) a ON a.level_actual IS NOT NULL;

GRANT SELECT ON forecast_errors TO wlm_ml;
