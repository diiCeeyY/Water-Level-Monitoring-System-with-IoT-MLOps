from datetime import timedelta

import pytest
from scripts.check_delivery_lead import delivery_lead

LOG = (
    "alert_decision alert_id=7 alert_type=LEVEL_LOW_PREDICTED "
    "forecast_issue_time_utc=2026-12-01T10:45:00Z decision_time_utc=2026-12-01T10:45:01Z\n"
    "telegram_api_ack alert_id=7 telegram_message_id=18 api_ack_time_utc=2026-12-01T10:45:02Z"
)


def test_lead_uses_client_time_and_preserves_seconds():
    crossing = "2026-12-01T17:00:00Z"
    assert delivery_lead(LOG, 18, "2026-12-01T12:00:00+01:00", crossing) == timedelta(hours=6)
    assert delivery_lead(LOG, 18, "2026-12-01T11:00:01Z", crossing) < timedelta(hours=6)


@pytest.mark.parametrize(
    "log", [LOG + "\n" + LOG, LOG.replace("LEVEL_LOW_PREDICTED", "PUMP_NO_FLOW"), ""]
)
def test_receipt_requires_matching_predicted_low(log):
    with pytest.raises(ValueError):
        delivery_lead(log, 18, "2026-12-01T11:00:00Z", "2026-12-01T17:00:00Z")


@pytest.mark.parametrize("receipt", ["2026-12-01T11:00:00", "2026-12-01T10:00:00Z"])
def test_receipt_requires_synchronized_time(receipt):
    with pytest.raises(ValueError):
        delivery_lead(LOG, 18, receipt, "2026-12-01T17:00:00Z")
