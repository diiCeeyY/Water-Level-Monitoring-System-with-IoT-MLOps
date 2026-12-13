"""The experimental fallback only applies to a missing point-forecast ETA."""

from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "eta,dry,profile_eta,expected",
    [
        (None, True, 24.0, True),
        (None, True, 24.25, False),
        (None, True, 0.0, False),
        (None, False, 6.0, False),
        (10.0, True, 6.0, False),
        (None, True, float("nan"), False),
    ],
)
def test_no_refill_guard(monkeypatch, eta, dry, profile_eta, expected):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from check_outage_fallback import fallback

    assert fallback(eta, dry, profile_eta, 24.0) is expected
