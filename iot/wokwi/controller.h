#pragma once

#include <cmath>
#include <cstdint>
#include "config.h"

// This is also exercised on the host with the same generated constants.
inline float distanceToLevelPct(float distanceCm) {
  const float height = fminf(TANK_HEIGHT_CM, fmaxf(0.0f, SENSOR_DISTANCE_EMPTY_CM - distanceCm));
  return height / TANK_HEIGHT_CM * 100.0f;
}

inline float levelPctToVolumeL(float levelPct) {
  const float height = fminf(100.0f, fmaxf(0.0f, levelPct)) * TANK_HEIGHT_CM / 100.0f;
  const float radius = TANK_DIAMETER_CM / 2.0f;
  return 3.14159265358979323846f * radius * radius * height / 1000.0f;
}

struct PumpController {
  bool on = false;
  bool locked = false;
  uint32_t startedAt = 0;
  uint32_t lockedAt = 0;
  float startLevel = 0;

  bool update(uint32_t now, bool sensorOk, float level) {
    // Unsigned differences remain correct across the ESP32 millis() wrap.
    if (locked && now - lockedAt >= PUMP_RETRY_DELAY_MS) locked = false;
    if (!sensorOk || level >= PUMP_OFF_AT_OR_ABOVE_PCT) {
      on = false;
    } else if (on) {
      if (now - startedAt >= PUMP_DRY_RUN_TIMEOUT_MS &&
          level < startLevel + PUMP_DRY_RUN_MIN_RISE_PCT) {
        on = false;
        locked = true;
        lockedAt = now;
      }
    } else if (!locked && level <= PUMP_ON_AT_OR_BELOW_PCT) {
      on = true;
      startedAt = now;
      startLevel = level;
    }
    return on;
  }
};
