"""Check one observed crossing against a matching individual Telegram delivery."""

import argparse
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path


def timestamp(value: str) -> datetime:
    instant = datetime.fromisoformat(value)
    if instant.tzinfo is None:
        raise ValueError("An explicit UTC offset is required")
    return instant.astimezone(timezone.utc)


def delivery_lead(log: str, message_id: int, received: str, crossing: str) -> timedelta:
    """Match a client's message ID to one worker decision in the same test run."""
    acknowledgments = re.findall(
        rf"telegram_api_ack alert_id=(\d+) telegram_message_id={message_id} api_ack_time_utc=(\S+)",
        log,
    )
    if len(acknowledgments) != 1:
        raise ValueError("Expected one matching individual Telegram acknowledgment")
    alert_id, ack = acknowledgments[0]
    decisions = re.findall(
        rf"alert_decision alert_id={alert_id} alert_type=LEVEL_LOW_PREDICTED "
        r"forecast_issue_time_utc=(\S+) decision_time_utc=(\S+)",
        log,
    )
    if len(decisions) != 1:
        raise ValueError("Expected one matching predicted-low decision")
    issue, decision = map(timestamp, decisions[0])
    receipt = timestamp(received)
    if not issue <= decision <= min(timestamp(ack), receipt):
        raise ValueError("Check the clock synchronization and event order")
    return timestamp(crossing) - receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="Worker log from a single real-time run")
    parser.add_argument("--message-id", type=int, required=True)
    parser.add_argument(
        "--received", required=True, help="First client observation with UTC offset"
    )
    parser.add_argument(
        "--crossing", required=True, help="Observed critical crossing with UTC offset"
    )
    args = parser.parse_args()
    try:
        lead = delivery_lead(
            args.log.read_text(encoding="utf-8"), args.message_id, args.received, args.crossing
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Observed lead for this message and crossing: {lead.total_seconds()} seconds")
    if lead < timedelta(hours=6):
        raise SystemExit("Below the six-hour deadline")
    print("Six-hour deadline met for this pair of observations.")


if __name__ == "__main__":
    main()
