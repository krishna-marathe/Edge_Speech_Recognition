# Mobile Energy & Battery Profiling Guide (EdgeASR — Phase 7B)

## 1. Measurement Mechanism (`EnergyProfiler.kt`)
During benchmark runs, `EnergyProfiler.kt` samples Android's `BatteryManager` at fixed intervals:
- `BATTERY_PROPERTY_CURRENT_NOW` (microamperes, `uA`)
- `BATTERY_PROPERTY_ENERGY_COUNTER` (nanowatt-hours, `nWh`, when supported by HAL)
- `BATTERY_PROPERTY_CHARGE_COUNTER` (microampere-hours, `uAh`)
- `EXTRA_VOLTAGE` (millivolts, `mV`) and `EXTRA_TEMPERATURE` (tenths of `°C`)
- `EXTRA_STATUS` / `EXTRA_PLUGGED` (charging state detection)

## 2. Automatic Validity Warnings
Because Android battery telemetry varies by OEM HAL and USB state, `EnergyProfiler.kt` automatically attaches explicit warnings to `summary.json` and the UI whenever:
- **USB / AC Charging Active**: Power draw cannot be isolated while plugged into ADB/USB power. **Unplug USB** or disable USB charging when measuring energy.
- **Unsupported Counters**: If `CURRENT_NOW` or `ENERGY_COUNTER` returns `Integer.MIN_VALUE` / `Long.MIN_VALUE` / `0`, the profiler reports `supported = false` instead of fabricating energy numbers.
- **Screen-On & Thermal State**: Screen backlight and background thermal throttling affect total device power; keep screen brightness fixed, airplane mode enabled, and allow cool-down between runs.

## 3. Recommended Physical Device Energy Protocol (SM-A156E)
1. Charge phone to ~80%, then **unplug USB cable** (or use wireless ADB over local Wi-Fi only if needed, though offline local-only trigger is cleanest).
2. Enable **Airplane Mode**, close background apps, and set fixed screen brightness.
3. Run `dev_clean_15` or repeated `sample.wav` benchmark in `EdgeASR`.
4. Reconnect USB after the run and pull `summary.json` from `/sdcard/Android/data/com.edgeasr.app/files/results/<timestamp>/`.
