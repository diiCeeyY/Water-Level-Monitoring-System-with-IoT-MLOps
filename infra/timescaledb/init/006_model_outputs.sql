\getenv ml_password DB_PASS_ML

CREATE TABLE IF NOT EXISTS forecasts (
  made_at        TIMESTAMPTZ NOT NULL,
  device_id      TEXT        NOT NULL,
  horizon_h      SMALLINT    NOT NULL CHECK (horizon_h IN (6, 24)),
  target_time    TIMESTAMPTZ NOT NULL,
  pred_level_pct DOUBLE PRECISION NOT NULL CHECK (pred_level_pct BETWEEN 0 AND 100),
  model_name     TEXT        NOT NULL,
  model_version  TEXT        NOT NULL,
  PRIMARY KEY (device_id, horizon_h, made_at)
);
SELECT create_hypertable(
  'forecasts',
  by_range('made_at', INTERVAL '30 days'),
  if_not_exists => TRUE
);

CREATE TABLE IF NOT EXISTS anomaly_scores (
  time          TIMESTAMPTZ NOT NULL,
  device_id     TEXT        NOT NULL,
  score         DOUBLE PRECISION NOT NULL,
  is_anomaly    BOOLEAN     NOT NULL,
  diagnosis     TEXT        NOT NULL,
  features      JSONB,
  model_version TEXT,
  PRIMARY KEY (device_id, time)
);
SELECT create_hypertable(
  'anomaly_scores',
  by_range('time', INTERVAL '30 days'),
  if_not_exists => TRUE
);

CREATE TABLE IF NOT EXISTS alerts (
  id                  BIGSERIAL PRIMARY KEY,
  time                TIMESTAMPTZ NOT NULL,
  device_id           TEXT        NOT NULL,
  alert_type          TEXT        NOT NULL,
  severity            TEXT        NOT NULL CHECK (severity IN ('info', 'warning', 'critical')),
  message             TEXT        NOT NULL,
  payload             JSONB,
  notified            BOOLEAN     NOT NULL DEFAULT FALSE,
  telegram_message_id BIGINT,
  resolved_at         TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS alerts_device_type_time_idx
  ON alerts (device_id, alert_type, time DESC);

CREATE TABLE IF NOT EXISTS monitoring_metrics (
  time          TIMESTAMPTZ NOT NULL,
  device_id     TEXT        NOT NULL,
  metric        TEXT        NOT NULL,
  value         DOUBLE PRECISION NOT NULL,
  model_version TEXT,
  details       JSONB
);
SELECT create_hypertable(
  'monitoring_metrics',
  by_range('time', INTERVAL '30 days'),
  if_not_exists => TRUE
);
CREATE UNIQUE INDEX IF NOT EXISTS monitoring_metrics_device_metric_time_uidx
  ON monitoring_metrics (device_id, metric, time);

CREATE TABLE IF NOT EXISTS retrain_events (
  id                 BIGSERIAL PRIMARY KEY,
  started_at         TIMESTAMPTZ NOT NULL,
  finished_at        TIMESTAMPTZ,
  trigger            TEXT        NOT NULL,
  reason             JSONB,
  champion_before    TEXT,
  challenger_version TEXT,
  mae_champion       DOUBLE PRECISION,
  mae_challenger     DOUBLE PRECISION,
  promoted           BOOLEAN,
  mlflow_run_id      TEXT
);

SELECT format('CREATE ROLE wlm_ml LOGIN PASSWORD %L', :'ml_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'wlm_ml')
\gexec

ALTER ROLE wlm_ml
  WITH LOGIN PASSWORD :'ml_password'
  NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;

SELECT format('GRANT CONNECT ON DATABASE %I TO wlm_ml', current_database())
\gexec
GRANT USAGE ON SCHEMA public TO wlm_ml;
GRANT SELECT ON measurements, devices, device_status, ground_truth_events TO wlm_ml;
GRANT SELECT, INSERT, UPDATE ON forecasts, anomaly_scores TO wlm_ml;
GRANT SELECT, INSERT ON alerts, retrain_events TO wlm_ml;
GRANT SELECT, INSERT, UPDATE ON monitoring_metrics TO wlm_ml;
GRANT UPDATE (resolved_at, notified, telegram_message_id) ON alerts TO wlm_ml;
GRANT USAGE, SELECT ON SEQUENCE alerts_id_seq, retrain_events_id_seq TO wlm_ml;
