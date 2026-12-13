from scripts.check_development import summarize_warnings


def test_summarize_warnings_reports_missed_crossings():
    result = summarize_warnings(
        {
            "warnings": {
                "status": "FAIL",
                "critical_crossings": [
                    {"lead_time_hours": 8.0, "meets_6h_target": True},
                    {"lead_time_hours": 0.5, "meets_6h_target": False},
                ],
                "false_alarms_per_week": 0.0,
            }
        }
    )

    assert result == {
        "status": "FAIL",
        "critical_crossings": 2,
        "timely_crossings": 1,
        "minimum_lead_hours": 0.5,
        "false_alarms_per_week": 0.0,
    }
