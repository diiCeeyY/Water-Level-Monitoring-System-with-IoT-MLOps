"""Prepare a fresh local Compose deployment without replacing existing credentials."""

from __future__ import annotations

import argparse
import os
import re
import secrets
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USERS = ("nodered", "replay", "healthcheck")


def fresh_environment(root: Path) -> str:
    template = (root / ".env.example").read_text(encoding="utf-8")
    firmware = (root / "iot/wokwi/config.h").read_text(encoding="utf-8")
    match = re.search(
        r'^#define MQTT_TOPIC_PREFIX "(wlm/tdia2-[a-z0-9-]+-[0-9a-f]{6})"$', firmware, re.MULTILINE
    )
    prefix = match.group(1) if match else "wlm/tdia2-group-000000"
    if prefix == "wlm/tdia2-group-000000":
        prefix = "wlm/tdia2-local-" + secrets.token_hex(3)
    replacements = {
        "MQTT_TOPIC_PREFIX": prefix,
        "MQTT_BRIDGE_CLIENT_ID": "wlm-bridge-" + secrets.token_hex(6),
        "TELEGRAM_BOT_TOKEN": "",
        "TELEGRAM_CHAT_ID": "",
        "TELEGRAM_ENABLED": "false",
        "MLFLOW_TRACKING_URI": "http://127.0.0.1:5000",
    }
    lines = []
    for line in template.splitlines():
        key, sep, value = line.partition("=")
        if sep and key in replacements:
            line = f"{key}={replacements[key]}"
        elif value == "CHANGEME":
            line = f"{key}={secrets.token_hex(24)}"
        lines.append(line)
    return "\n".join(lines) + "\n"


def write_new(path: Path, contents: str) -> None:
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(contents)


def render_bridge(root: Path) -> None:
    """Create the opt-in, inbound-only bridge. Never put local passwords on it."""
    from dotenv import dotenv_values

    values = dotenv_values(root / ".env", interpolate=False)
    directory = root / "infra/mosquitto/conf.d"
    rendered = (directory / "bridge.conf.template").read_text(encoding="utf-8")
    for key, pattern in {
        "MQTT_PUBLIC_HOST": r"[a-zA-Z0-9.-]+",
        "MQTT_PUBLIC_PORT": r"[0-9]{1,5}",
        "MQTT_BRIDGE_CLIENT_ID": r"[a-zA-Z0-9_-]+",
        "MQTT_TOPIC_PREFIX": r"wlm/tdia2-[a-z0-9]+(?:-[a-z0-9]+)*-[0-9a-f]{6}",
    }.items():
        value = values.get(key) or ""
        if (
            not re.fullmatch(pattern, value)
            or "CHANGEME" in value
            or value == "wlm/tdia2-group-000000"
        ):
            raise SystemExit(f"Configure a valid {key} in .env.")
        if key == "MQTT_PUBLIC_PORT" and not 1 <= int(value) <= 65535:
            raise SystemExit("MQTT_PUBLIC_PORT is outside the TCP range.")
        rendered = rendered.replace(f"@{key}@", value)
    dest = directory / "bridge.conf"
    if dest.exists():
        if dest.read_text(encoding="utf-8") != rendered:
            raise SystemExit("Existing bridge differs. Check local settings before replacing it.")
    else:
        # The broker drops privileges before reading include files. This file is public.
        write_new(dest, rendered)
        dest.chmod(0o644)
    print("Inbound-only bridge configured. Recreate the broker to load it.")


def setup(root: Path, *, env_only: bool = False) -> None:
    env = root / ".env"
    passwd = root / "infra/mosquitto/passwd"
    if not env.exists():
        if passwd.exists():
            raise SystemExit("Existing broker credentials found. Restore the matching .env first.")
        write_new(env, fresh_environment(root))
        print("Created a private .env with new local credentials. Telegram is disabled.")
    else:
        print("Kept existing .env.")
    if env_only:
        return
    if passwd.exists():
        if not passwd.is_file():
            raise SystemExit("Expected a file at infra/mosquitto/passwd.")
        print("Kept existing MQTT password file.")
        return

    # Use Compose's parser for quotes and interpolation. Only pass broker accounts
    # over stdin. No plaintext password in arguments, image layers or bind mounts.
    import json

    config = subprocess.check_output(
        ["docker", "compose", "--profile", "*", "config", "--format", "json"], cwd=root
    )
    services = json.loads(config)["services"]
    accounts = []
    for user, service in zip(USERS, ("nodered", "replay", "mosquitto"), strict=True):
        password = services[service]["environment"][f"MQTT_PASS_{user.upper()}"]
        if not password or password == "CHANGEME" or any(c in password for c in "\r\n"):
            raise SystemExit(f"Set a single-line MQTT password for {user} in .env.")
        accounts.append(f"{user}:{password}\n")
    hashes = subprocess.check_output(
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network",
            "none",
            "--tmpfs",
            "/work",
            "--entrypoint",
            "sh",
            services["mosquitto"]["image"],
            "-ec",
            "umask 077; cat >/work/passwd; mosquitto_passwd -U /work/passwd; cat /work/passwd",
        ],
        input="".join(accounts),
        text=True,
    )
    if [line.partition(":")[0] for line in hashes.splitlines()] != list(USERS) or any(
        ":$7$" not in line for line in hashes.splitlines()
    ):
        raise SystemExit("Mosquitto did not return a complete hashed password file.")
    write_new(passwd, hashes)
    print("Created private Mosquitto password file for the three local accounts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-only", action="store_true", help="Create only .env without Docker")
    parser.add_argument("--bridge", action="store_true", help="Render the inbound Wokwi bridge")
    args = parser.parse_args()
    setup(ROOT, env_only=args.env_only)
    if args.bridge:
        render_bridge(ROOT)
