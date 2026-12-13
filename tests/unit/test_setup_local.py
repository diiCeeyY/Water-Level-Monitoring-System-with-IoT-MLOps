import shutil
from pathlib import Path

import pytest
from dotenv import dotenv_values
from scripts.setup_local import render_bridge, setup

ROOT = Path(__file__).resolve().parents[2]


def test_setup_is_private_idempotent_and_bridge_is_explicit(tmp_path):
    for name in [
        ".env.example",
        "iot/wokwi/config.h",
        "infra/mosquitto/conf.d/bridge.conf.template",
    ]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    setup(tmp_path, env_only=True)
    env = tmp_path / ".env"
    config = dotenv_values(env)
    assert config["TELEGRAM_ENABLED"] == "false"
    assert not config["TELEGRAM_BOT_TOKEN"] and not config["TELEGRAM_CHAT_ID"]
    assert len({config[k] for k in ("API_ADMIN_TOKEN", "DB_PASS_ML", "POSTGRES_PASSWORD")}) == 3
    assert "CHANGEME" not in env.read_text()
    bridge = tmp_path / "infra/mosquitto/conf.d/bridge.conf"
    assert not bridge.exists()
    setup(tmp_path, env_only=True)
    assert config == dotenv_values(env)
    render_bridge(tmp_path)
    assert f"topic {config['MQTT_TOPIC_PREFIX']}/# in 0" in bridge.read_text()
    assert " out " not in bridge.read_text()
    assert config["MQTT_PASS_REPLAY"] not in bridge.read_text()
    bridge.write_text("custom")
    with pytest.raises(SystemExit, match="differs"):
        render_bridge(tmp_path)
    assert bridge.read_text() == "custom"


def test_setup_requires_matching_environment_for_an_existing_broker(tmp_path):
    passwd = tmp_path / "infra/mosquitto/passwd"
    passwd.parent.mkdir(parents=True)
    passwd.write_text("existing")
    with pytest.raises(SystemExit, match="Restore"):
        setup(tmp_path)
    assert not (tmp_path / ".env").exists()
    assert passwd.read_text() == "existing"
