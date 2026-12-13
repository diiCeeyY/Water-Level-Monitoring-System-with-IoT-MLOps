"""Load local integration passwords without printing or exporting them in shell history."""

import pytest


@pytest.fixture(autouse=True, scope="session")
def service_credentials(request):
    if any(
        item.get_closest_marker("integration") or item.get_closest_marker("stack")
        for item in request.session.items
    ):
        from dotenv import load_dotenv

        load_dotenv(override=False)
