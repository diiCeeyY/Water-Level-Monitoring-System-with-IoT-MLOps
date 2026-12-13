from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

import yaml
from apscheduler.schedulers.blocking import BlockingScheduler

from wlm.worker.jobs import predict_job, watchdog_job
from wlm.worker.monitor import monitor_job

logger = logging.getLogger(__name__)


def _watchdog_heartbeat() -> None:
    watchdog_job()
    Path("/tmp/wlm-watchdog").touch()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("apscheduler.executors.default").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    clock_mode = os.environ.get("CLOCK_MODE", "data")
    if clock_mode != "data":
        raise ValueError(f"Unsupported CLOCK_MODE={clock_mode!r}; the worker requires data time.")

    poll_seconds = int(os.environ.get("PREDICT_POLL_SECONDS", "5"))
    if poll_seconds < 1:
        raise ValueError("PREDICT_POLL_SECONDS must be at least 1.")
    params_path = Path(os.environ.get("PARAMS_PATH", "params.yaml"))
    with params_path.open(encoding="utf-8") as file:
        params = yaml.safe_load(file)
    if not isinstance(params, Mapping) or not isinstance(params.get("monitoring"), Mapping):
        raise ValueError("params.yaml must contain a monitoring mapping.")
    monitor_poll_seconds = int(params["monitoring"].get("poll_seconds", 60))
    if monitor_poll_seconds < 1:
        raise ValueError("MONITOR_POLL_SECONDS must be at least 1.")

    scheduler = BlockingScheduler(timezone="UTC")
    scheduler.add_job(
        predict_job,
        "interval",
        seconds=poll_seconds,
        id="predict",
        max_instances=1,
        coalesce=True,
    )
    scheduler.add_job(
        _watchdog_heartbeat,
        "interval",
        next_run_time=datetime.now(timezone.utc),
        seconds=60,
        id="watchdog",
        max_instances=1,
        coalesce=True,
    )
    scheduler.add_job(
        monitor_job,
        "interval",
        seconds=monitor_poll_seconds,
        id="monitor",
        max_instances=1,
        coalesce=True,
    )
    logger.info(
        "Starting data-time worker for %s (prediction poll: %ss, monitor poll: %ss)",
        os.environ.get("DEVICE_ID", "tank-01"),
        poll_seconds,
        monitor_poll_seconds,
    )
    scheduler.start()


if __name__ == "__main__":
    main()
