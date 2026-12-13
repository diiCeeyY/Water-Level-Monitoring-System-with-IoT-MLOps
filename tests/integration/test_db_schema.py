"""Integration checks use rollback-only transactions against a test database."""

import os

import psycopg
import pytest

pytestmark = pytest.mark.integration


def test_hypertable_roles_and_idempotent_measurements():
    config = dict(
        host="127.0.0.1",
        port=int(os.getenv("POSTGRES_HOST_PORT", "5433")),
        dbname=os.environ["POSTGRES_DB"],
    )
    with psycopg.connect(
        **config, user="wlm_grafana", password=os.environ["DB_PASS_GRAFANA"]
    ) as db:
        assert db.execute("""SELECT count(*) FROM timescaledb_information.hypertables
                            WHERE hypertable_name='measurements'""").fetchone() == (1,)
        assert (
            db.execute("""SELECT has_table_privilege('measurements', 'SELECT'),
                                   has_table_privilege('measurements','INSERT'),
                                   has_table_privilege('invalid_messages', 'SELECT')""").fetchone()
            == (True, False, False)
        )
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            db.execute("INSERT INTO measurements DEFAULT VALUES")
        db.rollback()
    with psycopg.connect(**config, user="wlm_ingest", password=os.environ["DB_PASS_INGEST"]) as db:
        with db.transaction(force_rollback=True):
            insert = """INSERT INTO measurements
                    (time,device_id,seq,sensor_ok,pump_on,source)
                    VALUES(now(),'tank-dbcheck',123,false,false,'replay')
                    ON CONFLICT (device_id,time) DO NOTHING"""
            assert db.execute(insert).rowcount == 1
            assert db.execute(insert).rowcount == 0
