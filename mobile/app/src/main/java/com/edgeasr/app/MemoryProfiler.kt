package com.edgeasr.app

import android.os.Debug
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

data class MemorySample(
    val timestampMs: Long,
    val totalPssKib: Int,
    val nativePssKib: Int,
    val javaPssKib: Int,
    val rssKib: Long,
    val nativeHeapMb: Double,
    val javaHeapMb: Double
)

data class MemoryProfileReport(
    val baselinePssKib: Int,
    val afterLoadPssKib: Int,
    val sampledPeakPssKib: Int,
    val sampledPeakRssKib: Long,
    val incrementalLoadPssKib: Int,
    val incrementalRunPssKib: Int,
    val nativeHeapMb: Double,
    val javaHeapMb: Double,
    val sampleIntervalMs: Long,
    val sampleCount: Int,
    val limitationNote: String
)

class MemoryProfiler(private val sampleIntervalMs: Long = 20L) {
    private val running = AtomicBoolean(false)
    private var thread: Thread? = null
    val samples = ArrayList<MemorySample>()

    companion object {
        fun captureNow(): MemorySample {
            val info = Debug.MemoryInfo()
            Debug.getMemoryInfo(info)
            val rt = Runtime.getRuntime()
            val javaMb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
            val nativeMb = Debug.getNativeHeapAllocatedSize() / (1024.0 * 1024.0)
            val rssKib = readSelfRssKib()
            return MemorySample(
                timestampMs = System.currentTimeMillis(),
                totalPssKib = info.totalPss,
                nativePssKib = info.nativePss,
                javaPssKib = info.dalvikPss,
                rssKib = rssKib,
                nativeHeapMb = nativeMb,
                javaHeapMb = javaMb
            )
        }

        private fun readSelfRssKib(): Long {
            return try {
                val statm = File("/proc/self/statm").readText().trim().split(Regex("\\s+"))
                if (statm.size >= 2) {
                    val residentPages = statm[1].toLong()
                    (residentPages * 4096L) / 1024L
                } else {
                    -1L
                }
            } catch (_: Exception) {
                -1L
            }
        }
    }

    fun start() {
        if (!running.compareAndSet(false, true)) return
        synchronized(samples) { samples.clear() }
        thread = Thread {
            while (running.get()) {
                val s = captureNow()
                synchronized(samples) { samples.add(s) }
                try {
                    Thread.sleep(sampleIntervalMs)
                } catch (_: InterruptedException) {
                    break
                }
            }
        }.apply { start() }
    }

    fun stopAndSummarize(baseline: MemorySample, afterLoad: MemorySample): MemoryProfileReport {
        running.set(false)
        thread?.join(1000)
        val finalSnap = captureNow()
        val all = synchronized(samples) {
            samples.add(finalSnap)
            samples.toList()
        }
        val peakPss = all.maxOfOrNull { it.totalPssKib } ?: finalSnap.totalPssKib
        val peakRss = all.maxOfOrNull { it.rssKib } ?: finalSnap.rssKib
        return MemoryProfileReport(
            baselinePssKib = baseline.totalPssKib,
            afterLoadPssKib = afterLoad.totalPssKib,
            sampledPeakPssKib = peakPss,
            sampledPeakRssKib = peakRss,
            incrementalLoadPssKib = afterLoad.totalPssKib - baseline.totalPssKib,
            incrementalRunPssKib = peakPss - afterLoad.totalPssKib,
            nativeHeapMb = finalSnap.nativeHeapMb,
            javaHeapMb = finalSnap.javaHeapMb,
            sampleIntervalMs = sampleIntervalMs,
            sampleCount = all.size,
            limitationNote = "Sampled via Debug.MemoryInfo every ${sampleIntervalMs}ms; not an exact hardware peak."
        )
    }
}
