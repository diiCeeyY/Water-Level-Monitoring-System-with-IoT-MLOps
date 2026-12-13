from __future__ import annotations

import httpx
import pytest

from wlm.alerts.telegram import TelegramConfig, TelegramDeliveryError, TelegramSender


def _config() -> TelegramConfig:
    return TelegramConfig(token="fake-test-token", chat_id="12345", enabled=True)


def test_telegram_sender_posts_message_and_returns_message_id():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/sendMessage")
        assert request.read()
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 88}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with TelegramSender(_config(), client=client) as sender:
        assert sender.send_message("test") == 88
    client.close()


def test_telegram_sender_honours_rate_limit_retry_after():
    responses = iter(
        [
            httpx.Response(
                429,
                json={"ok": False, "parameters": {"retry_after": 4}},
            ),
            httpx.Response(200, json={"ok": True, "result": {"message_id": 89}}),
        ]
    )
    sleeps: list[float] = []
    client = httpx.Client(transport=httpx.MockTransport(lambda request: next(responses)))
    with TelegramSender(_config(), client=client, sleep=sleeps.append, clock=lambda: 0.0) as sender:
        assert sender.send_message("test") == 89
    client.close()

    assert 4 in sleeps


def test_telegram_failure_does_not_include_bot_token():
    token = "secret-test-token"
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(401, text=token))
    )
    with TelegramSender(
        TelegramConfig(token=token, chat_id="12345", enabled=True), client=client
    ) as sender:
        with pytest.raises(TelegramDeliveryError) as error:
            sender.send_message("test")
    client.close()

    assert token not in str(error.value)


def test_telegram_sender_rejects_malformed_success_response():
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=[]))
    )
    with TelegramSender(_config(), client=client) as sender:
        with pytest.raises(TelegramDeliveryError, match="unsuccessful send result"):
            sender.send_message("test")
    client.close()
