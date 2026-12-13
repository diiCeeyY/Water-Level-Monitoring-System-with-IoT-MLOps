"""Measure an original 30-minute Wokwi communications window in TimescaleDB."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median

import psycopg
from dotenv import dotenv_values

DURATION = timedelta(minutes=30)
EXPECTED = 360


def summarize(rows, start: datetime, device_id: str) -> dict:
    sequences = [row[0] for row in rows]
    latencies = [row[1] for row in rows]
    received = len(set(sequences))
    continuous = bool(sequences) and all(
        later == earlier + 1 for earlier, later in zip(sequences, sequences[1:])
    )
    typical = median(latencies) if latencies else None
    return {
        "scope": "Wokwi telemetry arriving at TimescaleDB",
        "device_id": device_id,
        "window": {
            "start": start.isoformat(),
            "end": (start + DURATION).isoformat(),
            "duration_seconds": int(DURATION.total_seconds()),
        },
        "expected_messages": EXPECTED,
        "received_unique_sequence_numbers": received,
        "sequence": {"continuous": continuous},
        "latency_seconds": {
            "median": typical,
            "min": min(latencies, default=None),
            "max": max(latencies, default=None),
        },
        "passed": (
            continuous
            and 342 <= received <= EXPECTED
            and typical is not None
            and 0.0 <= typical < 2.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-id", default="tank-01")
    parser.add_argument("--port", type=int)
    parser.add_argument("--start", help="UTC timestamp of a completed window")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    env = dotenv_values(".env") | os.environ
    with psycopg.connect(
        host="127.0.0.1",
        port=args.port or int(env.get("POSTGRES_HOST_PORT", "5433")),
        user=env["POSTGRES_USER"],
        password=env["POSTGRES_PASSWORD"],
        dbname=env["POSTGRES_DB"],
        autocommit=True,
    ) as db:
        now = db.execute("SELECT clock_timestamp()").fetchone()[0]
        if args.start:
            start = datetime.fromisoformat(args.start)
            if start.tzinfo is None or start.utcoffset() != timedelta(0):
                parser.error("--start must include a UTC offset")
        else:
            start = now.astimezone(timezone.utc)
            print(
                f"Collecting a 30-minute Wokwi window starting at {start.isoformat()}", flush=True
            )
            time.sleep(DURATION.total_seconds())
            now = db.execute("SELECT clock_timestamp()").fetchone()[0]
        if now < start + DURATION:
            parser.error("The selected 30-minute window has yet to end.")
        rows = db.execute(
            """
            SELECT seq, EXTRACT(EPOCH FROM ingested_at - time)::double precision
            FROM measurements WHERE source = 'wokwi' AND device_id = %s
              AND ingested_at >= %s AND ingested_at < %s
            ORDER BY seq
            """,
            (args.device_id, start, start + DURATION),
        ).fetchall()

    result = summarize(rows, start, args.device_id)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
