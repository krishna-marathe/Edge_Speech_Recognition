package com.edgeasr.app

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import java.util.concurrent.atomic.AtomicBoolean

data class EnergySample(
    val timestampMs: Long,
    val currentMicroAmps: Int,
    val voltageMilliVolts: Int,
    val powerMilliWatts: Double
)

data class EnergyReport(
    val supported: Boolean,
    val isCharging: Boolean,
    val batteryLevelPct: Int,
    val thermalStatus: String,
    val screenInteractive: Boolean,
    val durationSec: Double,
    val estimatedEnergyJoules: Double?,
    val estimatedEnergyMilliWattHours: Double?,
    val avgPowerMilliWatts: Double?,
    val sampleCount: Int,
    val limitationNote: String
)

class EnergyProfiler(private val context: Context, private val sampleIntervalMs: Long = 200L) {
    private val running = AtomicBoolean(false)
    private var thread: Thread? = null
    val samples = ArrayList<EnergySample>()

    private fun readBatteryState(): Triple<Boolean, Int, Int> {
        val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val status = intent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val plugged = intent?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0
        val isCharging = status == BatteryManager.BATTERY_STATUS_CHARGING || plugged != 0
        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val voltageMv = intent?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1) ?: -1
        return Triple(isCharging, level, voltageMv)
    }

    private fun readThermalStatus(): String {
        val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return "unknown"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            return when (pm.currentThermalStatus) {
                PowerManager.THERMAL_STATUS_NONE -> "NONE"
                PowerManager.THERMAL_STATUS_LIGHT -> "LIGHT"
                PowerManager.THERMAL_STATUS_MODERATE -> "MODERATE"
                PowerManager.THERMAL_STATUS_SEVERE -> "SEVERE"
                PowerManager.THERMAL_STATUS_CRITICAL -> "CRITICAL"
                else -> "OTHER(${pm.currentThermalStatus})"
            }
        }
        return "API<29"
    }

    fun start() {
        if (!running.compareAndSet(false, true)) return
        synchronized(samples) { samples.clear() }
        val bm = context.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager
        thread = Thread {
            while (running.get()) {
                val currUa = bm?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW) ?: Int.MIN_VALUE
                val (_, _, voltMv) = readBatteryState()
                if (currUa != Int.MIN_VALUE && voltMv > 0) {
                    val powerMw = (kotlin.math.abs(currUa.toDouble()) / 1000.0) * (voltMv.toDouble() / 1000.0)
                    synchronized(samples) {
                        samples.add(EnergySample(System.currentTimeMillis(), currUa, voltMv, powerMw))
                    }
                }
                try {
                    Thread.sleep(sampleIntervalMs)
                } catch (_: InterruptedException) {
                    break
                }
            }
        }.apply { start() }
    }

    fun stopAndSummarize(startTimeMs: Long): EnergyReport {
        running.set(false)
        thread?.join(1000)
        val endMs = System.currentTimeMillis()
        val durSec = ((endMs - startTimeMs).coerceAtLeast(1L)) / 1000.0

        val (isCharging, level, _) = readBatteryState()
        val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
        val screenOn = pm?.isInteractive ?: true
        val thermal = readThermalStatus()
        val snap = synchronized(samples) { samples.toList() }

        if (snap.isEmpty()) {
            return EnergyReport(
                supported = false,
                isCharging = isCharging,
                batteryLevelPct = level,
                thermalStatus = thermal,
                screenInteractive = screenOn,
                durationSec = durSec,
                estimatedEnergyJoules = null,
                estimatedEnergyMilliWattHours = null,
                avgPowerMilliWatts = null,
                sampleCount = 0,
                limitationNote = "BatteryManager.BATTERY_PROPERTY_CURRENT_NOW unavailable on this device."
            )
        }

        val avgPowerMw = snap.map { it.powerMilliWatts }.average()
        val energyJ = (avgPowerMw / 1000.0) * durSec
        val energyMwh = avgPowerMw * (durSec / 3600.0)
        val note = if (isCharging) {
            "WARNING: Device is USB/AC charging; current readings include charge/system draw and are NOT isolated inference energy."
        } else {
            "Unplugged BatteryManager current*voltage integration; includes total system/screen draw."
        }

        return EnergyReport(
            supported = true,
            isCharging = isCharging,
            batteryLevelPct = level,
            thermalStatus = thermal,
            screenInteractive = screenOn,
            durationSec = durSec,
            estimatedEnergyJoules = energyJ,
            estimatedEnergyMilliWattHours = energyMwh,
            avgPowerMilliWatts = avgPowerMw,
            sampleCount = snap.size,
            limitationNote = note
        )
    }
}
