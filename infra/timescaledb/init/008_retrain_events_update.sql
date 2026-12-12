GRANT UPDATE (
  champion_before,
  finished_at,
  reason,
  challenger_version,
  mae_champion,
  mae_challenger,
  promoted,
  mlflow_run_id
) ON retrain_events TO wlm_ml;
