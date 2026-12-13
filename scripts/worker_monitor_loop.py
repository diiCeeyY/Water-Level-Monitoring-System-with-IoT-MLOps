"""Run the worker's production monitoring job continuously for the fixture."""

from __future__ import annotations

import logging
import os
import time

from wlm.worker.monitor import monitor_job


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    interval = int(os.environ.get("WORKER_MONITOR_INTERVAL_SECONDS", "1"))
    if interval < 1:
        raise ValueError("WORKER_MONITOR_INTERVAL_SECONDS must be at least one.")
    logging.getLogger(__name__).info("Starting isolated worker monitor loop (%ss)", interval)
    while True:
        monitor_job()
        time.sleep(interval)


if __name__ == "__main__":
    main()
