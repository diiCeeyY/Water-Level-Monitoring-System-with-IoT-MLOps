\getenv mlflow_password MLFLOW_DB_PASSWORD

SELECT format('CREATE ROLE mlflow LOGIN PASSWORD %L', :'mlflow_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mlflow')
\gexec

ALTER ROLE mlflow
  WITH LOGIN PASSWORD :'mlflow_password'
  NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;

SELECT format('CREATE DATABASE mlflow OWNER mlflow')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = 'mlflow')
\gexec

SELECT format('ALTER DATABASE %I OWNER TO mlflow', 'mlflow')
\gexec
