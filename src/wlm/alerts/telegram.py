from __future__ import annotations

import argparse
import logging
import os
import time
from dataclasses import dataclass
from typing import Callable

import httpx

logger = logging.getLogger(__name__)


class TelegramDeliveryError(RuntimeError):
    """A sanitized Telegram API delivery failure."""


@dataclass(frozen=True)
class TelegramConfig:
    token: str
    chat_id: str
    enabled: bool

    @property
    def incomplete(self) -> bool:
        return (
            not self.token
            or not self.chat_id
            or self.token.casefold() == "changeme"
            or self.chat_id.casefold() == "changeme"
        )

    @classmethod
    def from_environment(cls) -> TelegramConfig:
        return cls(
            token=os.environ.get("TELEGRAM_BOT_TOKEN", "").strip(),
            chat_id=os.environ.get("TELEGRAM_CHAT_ID", "").strip(),
            enabled=os.environ.get("TELEGRAM_ENABLED", "false").strip().casefold()
            in {"1", "true", "yes", "on"},
        )


class TelegramSender:
    def __init__(
        self,
        config: TelegramConfig,
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if config.incomplete:
            raise TelegramDeliveryError("Telegram bot token and chat ID must be configured.")
        self._config = config
        self._client = client or httpx.Client(timeout=10.0)
        self._owns_client = client is None
        self._sleep = sleep
        self._clock = clock
        self._last_request_at: float | None = None

    def __enter__(self) -> TelegramSender:
        return self

    def __exit__(self, *_: object) -> None:
        if self._owns_client:
            self._client.close()

    def send_message(self, message: str) -> int:
        url = f"https://api.telegram.org/bot{self._config.token}/sendMessage"
        payload = {
            "chat_id": self._config.chat_id,
            "text": message,
            "disable_web_page_preview": True,
        }
        for attempt in range(3):
            if self._last_request_at is not None:
                delay = 1.0 - (self._clock() - self._last_request_at)
                if delay > 0:
                    self._sleep(delay)
            self._last_request_at = self._clock()
            try:
                response = self._client.post(url, json=payload)
            except httpx.RequestError:
                if attempt == 2:
                    raise TelegramDeliveryError("Telegram request failed after retries.") from None
                self._sleep(2**attempt)
                continue

            if response.status_code == 429:
                if attempt == 2:
                    raise TelegramDeliveryError("Telegram rate limit persisted after retries.")
                retry_after = _retry_after(response)
                self._sleep(retry_after if retry_after is not None else 2**attempt)
                continue
            if response.status_code >= 500:
                if attempt == 2:
                    raise TelegramDeliveryError("Telegram server failed after retries.")
                self._sleep(2**attempt)
                continue
            if response.is_error:
                raise TelegramDeliveryError(
                    f"Telegram rejected the request with HTTP {response.status_code}."
                )
            try:
                result = response.json()
            except ValueError:
                raise TelegramDeliveryError("Telegram returned an invalid response.") from None
            result_data = result.get("result") if isinstance(result, dict) else None
            message_id = result_data.get("message_id") if isinstance(result_data, dict) else None
            if (
                not isinstance(result, dict)
                or result.get("ok") is not True
                or not isinstance(message_id, int)
            ):
                raise TelegramDeliveryError("Telegram returned an unsuccessful send result.")
            return message_id
        raise TelegramDeliveryError("Telegram request exhausted its retry budget.")


def _retry_after(response: httpx.Response) -> float | None:
    try:
        retry_after = float(response.json()["parameters"]["retry_after"])
    except (ValueError, KeyError, TypeError):
        return None
    return retry_after if retry_after > 0 else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Send or preview a Telegram test alert.")
    parser.add_argument("--test", action="store_true", help="Send a test message.")
    parser.add_argument("--dry-run", action="store_true", help="Print the test message only.")
    args = parser.parse_args()
    if not args.test:
        parser.error("Specify --test.")
    message = "TEST | tank-01\nWater Level Monitoring Telegram delivery test."
    if args.dry_run:
        print(message)
        return
    config = TelegramConfig.from_environment()
    if not config.enabled:
        parser.error("Set TELEGRAM_ENABLED=true before sending a real test message.")
    with TelegramSender(config) as sender:
        message_id = sender.send_message(message)
    logger.info("Telegram test delivered (message id %s).", message_id)


if __name__ == "__main__":
    main()
