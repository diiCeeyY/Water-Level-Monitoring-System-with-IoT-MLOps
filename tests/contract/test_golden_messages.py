"""Run the checked-in Node-RED function with the same payloads as Python."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from jsonschema import ValidationError

from wlm.schema import validate_payload
from wlm.tank import load_tank_config

ROOT = Path(__file__).resolve().parents[2]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is required for flow contracts")


def _node_results(cases):
    nodes = json.loads((ROOT / "infra/nodered/flows.json").read_text())
    body = next(n["func"] for n in nodes if n["type"] == "function")
    tank = yaml.safe_load((ROOT / "config/tank.yaml").read_text())
    script = """
const {body, tank, cases} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const validate = new Function('msg', 'global', 'env', body);
Date.now = () => Date.parse('2026-11-07T14:32:00Z');
process.stdout.write(JSON.stringify(cases.map(payload => {
    const msg = {payload, topic:'wlm/test/tank-01/telemetry'};
    const out = validate(msg, {get: () => tank}, {get: () => undefined});
    return !!out[0];
})));
"""
    proc = subprocess.run(
        [NODE, "-e", script],
        input=json.dumps(dict(body=body, tank=tank, cases=cases)),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_validators_agree_on_schema_geometry_and_millisecond_timestamps():
    examples = ROOT / "schemas/examples"
    payload = json.loads((examples / "valid_midlevel.json").read_text())
    rows = [json.loads(p.read_text()) for p in sorted(examples.glob("*.json"))]
    rows.extend(
        [
            dict(payload, ts="2026-11-07T14:32:00.647Z"),
            dict(payload, level_pct=69),
            dict(payload, volume_l=250),
            dict(payload, ts="2026-02-30T00:00:00Z", source="replay"),
            dict(payload, extra=True),
        ]
    )
    expected = []
    for row in rows:
        try:
            validate_payload(row, tank=load_tank_config())
            expected.append(True)
        except (ValidationError, ValueError):
            expected.append(False)
    assert _node_results(rows) == expected


def test_replay_only_permits_historical_timestamps_and_live_prefix_matches_device():
    payload = json.loads((ROOT / "schemas/examples/valid_midlevel.json").read_text())
    stale = dict(payload, ts="2026-01-01T00:00:00Z")
    assert _node_results(
        [
            stale,
            dict(stale, source="replay"),
            dict(payload, device_id="tank-02"),
            dict(payload, source="replay", ts="2026-11-08T14:32:01Z"),
        ]
    ) == [False, True, False, False]
