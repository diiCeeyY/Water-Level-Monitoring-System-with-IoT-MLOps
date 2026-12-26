"""Compile the relay logic from the actual ESP32 sketch on a host C++ compiler."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _host_compiler():
    for name in ("g++", "clang++", "zig"):
        path = shutil.which(name)
        if path:
            return [path, "c++"] if name == "zig" else [path]
    return []


@pytest.mark.skipif(not _host_compiler(), reason="Host C++ compiler unavailable")
def test_relay_thresholds_dry_run_retry_and_sensor_fault(tmp_path):
    source = tmp_path / "check.cpp"
    source.write_text(
        """
#include <cassert>
#include "controller.h"

int main() {
    assert(fabs(distanceToLevelPct(120) - 30) < 0.01);
    assert(fabs(distanceToLevelPct(25) - 93.333) < 0.01);
    assert(fabs(distanceToLevelPct(87) - 52) < 0.01);
    assert(fabs(levelPctToVolumeL(70) - 824.668) < 0.01);
    PumpController pump;
    assert(!pump.update(0, true, 35.01));
    assert(pump.update(1, true, 35));
    assert(pump.update(2, true, 89.99));
    assert(!pump.update(3, true, 90));
    assert(!pump.update(4, true, 52));
    assert(pump.update(5, true, 30));
    assert(!pump.update(6, false, 0));
    const uint32_t start = UINT32_MAX - 500u;
    assert(pump.update(start, true, 30));
    assert(pump.update(start + 599999, true, 30.99));
    assert(!pump.update(start + 600000, true, 30.99));
    assert(pump.locked);
    assert(!pump.update(start + 2399999, true, 27));
    assert(pump.update(start + 2400000, true, 27));
    assert(pump.update(start + 3000000, true, 28));
    assert(!pump.locked);
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / ("check.exe" if os.name == "nt" else "check")
    subprocess.run(
        [*_host_compiler(), "-std=c++17", "-I", ROOT / "iot/wokwi", source, "-o", exe],
        check=True,
    )
    subprocess.run([exe], check=True)
