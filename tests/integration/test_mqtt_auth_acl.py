from __future__ import annotations

import os
import threading
import uuid

import paho.mqtt.client as mqtt
import pytest


def _connect(
    *,
    username: str | None,
    password: str | None,
) -> tuple[mqtt.Client, threading.Event, list[object]]:
    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=f"wlm-ci-{uuid.uuid4().hex}",
    )
    if username is not None:
        client.username_pw_set(username, password)

    connected = threading.Event()
    result: list[object] = []

    def on_connect(
        client: mqtt.Client,
        userdata: object,
        flags: mqtt.ConnectFlags,
        reason_code: mqtt.ReasonCode,
        properties: mqtt.Properties | None,
    ) -> None:
        result.append(reason_code)
        connected.set()

    client.on_connect = on_connect
    client.connect(
        os.environ.get("TEST_MQTT_HOST", "127.0.0.1"),
        int(os.environ.get("MQTT_HOST_PORT", "1883")),
        keepalive=5,
    )
    client.loop_start()
    if not connected.wait(timeout=5):
        client.loop_stop()
        client.disconnect()
        raise AssertionError("MQTT connection was not acknowledged")
    return client, connected, result


@pytest.mark.integration
def test_broker_rejects_anonymous_client() -> None:
    client, _, result = _connect(username=None, password=None)
    try:
        assert result[0].is_failure
    finally:
        client.loop_stop()
        client.disconnect()


@pytest.mark.integration
def test_replay_client_cannot_receive_telemetry() -> None:
    received = threading.Event()
    subscriber = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=f"wlm-ci-sub-{uuid.uuid4().hex}",
    )
    subscriber.username_pw_set(
        os.environ["MQTT_USER_REPLAY"],
        os.environ["MQTT_PASS_REPLAY"],
    )
    subscriber.on_message = lambda client, userdata, message: received.set()

    acknowledged = threading.Event()

    def on_subscribe(
        client: mqtt.Client,
        userdata: object,
        mid: int,
        codes: list[mqtt.ReasonCode],
        properties: mqtt.Properties | None,
    ) -> None:
        acknowledged.set()

    subscriber.on_subscribe = on_subscribe
    subscriber.connect(
        os.environ.get("TEST_MQTT_HOST", "127.0.0.1"),
        int(os.environ.get("MQTT_HOST_PORT", "1883")),
        keepalive=5,
    )
    subscriber.loop_start()
    publisher, _, result = _connect(
        username=os.environ["MQTT_USER_REPLAY"],
        password=os.environ["MQTT_PASS_REPLAY"],
    )
    try:
        assert not result[0].is_failure
        topic = f"wlm/ci/{uuid.uuid4().hex}/telemetry"
        return_code, _ = subscriber.subscribe(topic, qos=1)
        assert return_code == mqtt.MQTT_ERR_SUCCESS
        assert acknowledged.wait(timeout=5)
        info = publisher.publish(topic, b'{"ci":true}', qos=1)
        info.wait_for_publish(timeout=5)
        assert info.is_published()
        assert not received.wait(timeout=1)
    finally:
        publisher.loop_stop()
        publisher.disconnect()
        subscriber.loop_stop()
        subscriber.disconnect()


@pytest.mark.integration
def test_replay_can_publish_to_nodered_telemetry_subscription() -> None:
    received = threading.Event()
    payloads: list[bytes] = []
    subscriber = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=f"wlm-ci-sub-{uuid.uuid4().hex}",
    )
    subscriber.username_pw_set(
        os.environ["MQTT_USER_NODERED"],
        os.environ["MQTT_PASS_NODERED"],
    )
    subscriber.on_message = lambda client, userdata, message: (
        payloads.append(message.payload),
        received.set(),
    )
    subscriber.connect(
        os.environ.get("TEST_MQTT_HOST", "127.0.0.1"),
        int(os.environ.get("MQTT_HOST_PORT", "1883")),
        keepalive=5,
    )
    subscriber.loop_start()
    try:
        subscriber.subscribe("wlm/ci/+/telemetry", qos=1)
        publisher, _, result = _connect(
            username=os.environ["MQTT_USER_REPLAY"],
            password=os.environ["MQTT_PASS_REPLAY"],
        )
        try:
            assert not result[0].is_failure
            topic = f"wlm/ci/{uuid.uuid4().hex}/telemetry"
            info = publisher.publish(topic, b'{"ci":true}', qos=1)
            info.wait_for_publish(timeout=5)
            assert info.is_published()
            assert received.wait(timeout=5)
            assert payloads == [b'{"ci":true}']
        finally:
            publisher.loop_stop()
            publisher.disconnect()
    finally:
        subscriber.loop_stop()
        subscriber.disconnect()
