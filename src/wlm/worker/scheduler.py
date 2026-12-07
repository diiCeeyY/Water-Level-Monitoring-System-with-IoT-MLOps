from __future__ import annotations

import logging
import os

from apscheduler.schedulers.blocking import BlockingScheduler

from wlm.worker.jobs import predict_job, watchdog_job

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    clock_mode = os.environ.get("CLOCK_MODE", "data")
    if clock_mode != "data":
        raise ValueError(f"Unsupported CLOCK_MODE={clock_mode!r}; the worker requires data time.")

    poll_seconds = int(os.environ.get("PREDICT_POLL_SECONDS", "5"))
    if poll_seconds < 1:
        raise ValueError("PREDICT_POLL_SECONDS must be at least 1.")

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
        watchdog_job,
        "interval",
        seconds=60,
        id="watchdog",
        max_instances=1,
        coalesce=True,
    )
    logger.info(
        "Starting data-time worker for %s (prediction poll: %ss)",
        os.environ.get("DEVICE_ID", "tank-01"),
        poll_seconds,
    )
    scheduler.start()


if __name__ == "__main__":
    main()
