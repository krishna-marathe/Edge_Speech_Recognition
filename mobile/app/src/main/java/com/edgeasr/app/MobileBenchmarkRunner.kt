package com.edgeasr.app

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

data class DatasetSample(
    val sampleId: String,
    val audioFile: String,
    val durationSec: Double,
    val split: String,
    val referenceText: String
)

data class BenchmarkSummary(
    val modelId: String,
    val datasetId: String,
    val threads: Int,
    val warmups: Int,
    val repetitions: Int,
    val coldLoadMs: Long,
    val werPercent: Double,
    val substitutions: Int,
    val deletions: Int,
    val insertions: Int,
    val infMeanMs: Double,
    val infMedianMs: Double,
    val infStdMs: Double,
    val infP95Ms: Double,
    val e2eMedianMs: Double,
    val aggregateInfRtf: Double,
    val aggregateE2eRtf: Double,
    val memoryReport: MemoryProfileReport,
    val energyReport: EnergyReport,
    val exportedDir: File
)

class MobileBenchmarkRunner(
    private val context: Context,
    private val engine: WhisperOnnxEngine
) {
    fun loadDevClean15(): List<DatasetSample> {
        val txt = context.assets.open("datasets/dev_clean_15/manifest.json").use {
            it.readBytes().toString(Charsets.UTF_8)
        }
        val arr = JSONObject(txt).getJSONArray("samples")
        val list = ArrayList<DatasetSample>(arr.length())
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            list.add(
                DatasetSample(
                    sampleId = o.getString("sample_id"),
                    audioFile = o.getString("audio_file"),
                    durationSec = o.getDouble("duration_s"),
                    split = o.getString("split"),
                    referenceText = o.getString("reference_text")
                )
            )
        }
        return list
    }

    fun runBenchmark(
        spec: ModelSpec,
        datasetMode: String, // "sample_wav" or "dev_clean_15"
        threads: Int,
        warmups: Int,
        repetitions: Int,
        cancelFlag: AtomicBoolean,
        onProgress: (String) -> Unit
    ): BenchmarkSummary {
        val samples = if (datasetMode == "dev_clean_15") {
            loadDevClean15()
        } else {
            listOf(DatasetSample("sample_wav", "audio/sample.wav", 4.872, "smoke_fixture", "Artificial intelligence is transforming the future of mobile computing."))
        }

        val baselineMem = MemoryProfiler.captureNow()
        onProgress("Cold-loading ${spec.id} (threads=$threads)...")
        val coldLoadMs = engine.loadModel(spec, intraOpThreads = threads, forceReload = true)
        val afterLoadMem = MemoryProfiler.captureNow()

        val memProfiler = MemoryProfiler(20L)
        val energyProfiler = EnergyProfiler(context, 200L)
        val startMs = System.currentTimeMillis()
        memProfiler.start()
        energyProfiler.start()

        val predCsv = StringBuilder("sample_id,duration_s,inf_ms,e2e_ms,content_tokens,reference_raw,prediction_raw\n")
        val repsCsv = StringBuilder("sample_id,repetition,duration_s,enc_ms,step0_ms,cached_ms,inf_ms,e2e_ms,inf_rtf\n")

        val refs = ArrayList<String>()
        val hyps = ArrayList<String>()
        val infMsList = ArrayList<Double>()
        val e2eMsList = ArrayList<Double>()
        var totalInfSec = 0.0
        var totalE2eSec = 0.0
        var totalAudioSec = 0.0

        try {
            // Warm-up on first clip
            val firstAsset = if (datasetMode == "dev_clean_15") "datasets/dev_clean_15/${samples[0].audioFile}" else samples[0].audioFile
            val warmupAudio = context.assets.open(firstAsset).use { WavReader.readWav(it, 16000) }
            for (w in 1..warmups) {
                if (cancelFlag.get()) throw InterruptedException("Benchmark cancelled")
                onProgress("Warm-up $w/$warmups...")
                engine.transcribeAudioData(warmupAudio)
            }

            // Accuracy pass over all samples
            for ((idx, s) in samples.withIndex()) {
                if (cancelFlag.get()) throw InterruptedException("Benchmark cancelled")
                onProgress("Accuracy ${idx + 1}/${samples.size}: ${s.sampleId}")
                val path = if (datasetMode == "dev_clean_15") "datasets/dev_clean_15/${s.audioFile}" else s.audioFile
                val audio = context.assets.open(path).use { WavReader.readWav(it, 16000) }
                val res = engine.transcribeAudioData(audio)
                refs.add(s.referenceText)
                hyps.add(res.transcription)
                val safeRef = s.referenceText.replace("\"", "\"\"")
                val safeHyp = res.transcription.replace("\"", "\"\"")
                predCsv.append("${s.sampleId},${res.audioDurationSec},${res.inferenceLatencyMs},${res.endToEndLatencyMs},${res.generatedContentTokens},\"$safeRef\",\"$safeHyp\"\n")
            }

            // Performance repetitions (first up to 5 clips)
            val perfClips = samples.take(5)
            for ((cIdx, s) in perfClips.withIndex()) {
                val path = if (datasetMode == "dev_clean_15") "datasets/dev_clean_15/${s.audioFile}" else s.audioFile
                val audio = context.assets.open(path).use { WavReader.readWav(it, 16000) }
                for (r in 1..repetitions) {
                    if (cancelFlag.get()) throw InterruptedException("Benchmark cancelled")
                    onProgress("Perf clip ${cIdx + 1}/${perfClips.size}, rep $r/$repetitions")
                    val res = engine.transcribeAudioData(audio)
                    infMsList.add(res.inferenceLatencyMs.toDouble())
                    e2eMsList.add(res.endToEndLatencyMs.toDouble())
                    totalInfSec += res.inferenceLatencyMs / 1000.0
                    totalE2eSec += res.endToEndLatencyMs / 1000.0
                    totalAudioSec += res.audioDurationSec
                    repsCsv.append(
                        String.format(
                            Locale.US,
                            "%s,%d,%.3f,%d,%d,%d,%d,%d,%.4f\n",
                            s.sampleId, r, res.audioDurationSec, res.encoderMs, res.firstDecoderStepMs,
                            res.cachedDecoderMs, res.inferenceLatencyMs, res.endToEndLatencyMs, res.inferenceRtf
                        )
                    )
                }
            }
        } finally {
            // Always stop profilers cleanly
        }

        val memReport = memProfiler.stopAndSummarize(baselineMem, afterLoadMem)
        val energyReport = energyProfiler.stopAndSummarize(startMs)
        val wer = WerEvaluator.computeCorpusWer(refs, hyps)

        val memCsv = StringBuilder("timestamp_ms,total_pss_kib,native_pss_kib,java_pss_kib,rss_kib,native_heap_mb,java_heap_mb\n")
        for (ms in memProfiler.samples) {
            memCsv.append("${ms.timestampMs},${ms.totalPssKib},${ms.nativePssKib},${ms.javaPssKib},${ms.rssKib},${String.format(Locale.US, "%.2f", ms.nativeHeapMb)},${String.format(Locale.US, "%.2f", ms.javaHeapMb)}\n")
        }

        val (mean, med, std, p95) = stats(infMsList)
        val (_, e2eMed, _, _) = stats(e2eMsList)
        val aggInfRtf = if (totalAudioSec > 0.0) totalInfSec / totalAudioSec else 0.0
        val aggE2eRtf = if (totalAudioSec > 0.0) totalE2eSec / totalAudioSec else 0.0

        val summaryJson = JSONObject().apply {
            put("model_id", spec.id)
            put("precision", spec.precision)
            put("dataset_id", datasetMode)
            put("threads", threads)
            put("warmups", warmups)
            put("repetitions", repetitions)
            put("cold_load_ms", coldLoadMs)
            put("wer_percent", wer.werPercent)
            put("substitutions", wer.substitutions)
            put("deletions", wer.deletions)
            put("insertions", wer.insertions)
            put("inf_mean_ms", mean)
            put("inf_median_ms", med)
            put("inf_std_ms", std)
            put("inf_p95_ms", p95)
            put("e2e_median_ms", e2eMed)
            put("aggregate_inf_rtf", aggInfRtf)
            put("aggregate_e2e_rtf", aggE2eRtf)
            put("device", ResultExporter.getDeviceMetadata())
            put("memory", JSONObject().apply {
                put("baseline_pss_kib", memReport.baselinePssKib)
                put("after_load_pss_kib", memReport.afterLoadPssKib)
                put("sampled_peak_pss_kib", memReport.sampledPeakPssKib)
                put("sampled_peak_rss_kib", memReport.sampledPeakRssKib)
                put("sample_interval_ms", memReport.sampleIntervalMs)
                put("sample_count", memReport.sampleCount)
                put("limitation_note", memReport.limitationNote)
            })
            put("energy", JSONObject().apply {
                put("supported", energyReport.supported)
                put("is_charging", energyReport.isCharging)
                put("battery_level_pct", energyReport.batteryLevelPct)
                put("thermal_status", energyReport.thermalStatus)
                put("estimated_energy_j", energyReport.estimatedEnergyJoules)
                put("avg_power_mw", energyReport.avgPowerMilliWatts)
                put("limitation_note", energyReport.limitationNote)
            })
        }

        val outDir = ResultExporter.exportBenchmarkRun(
            context, summaryJson, predCsv.toString(), repsCsv.toString(), memCsv.toString()
        )

        return BenchmarkSummary(
            modelId = spec.id,
            datasetId = datasetMode,
            threads = threads,
            warmups = warmups,
            repetitions = repetitions,
            coldLoadMs = coldLoadMs,
            werPercent = wer.werPercent,
            substitutions = wer.substitutions,
            deletions = wer.deletions,
            insertions = wer.insertions,
            infMeanMs = mean,
            infMedianMs = med,
            infStdMs = std,
            infP95Ms = p95,
            e2eMedianMs = e2eMed,
            aggregateInfRtf = aggInfRtf,
            aggregateE2eRtf = aggE2eRtf,
            memoryReport = memReport,
            energyReport = energyReport,
            exportedDir = outDir
        )
    }

    private fun stats(vals: List<Double>): List<Double> {
        if (vals.isEmpty()) return listOf(0.0, 0.0, 0.0, 0.0)
        val sorted = vals.sorted()
        val mean = sorted.average()
        val med = sorted[sorted.size / 2]
        val variance = if (sorted.size > 1) sorted.sumOf { (it - mean) * (it - mean) } / (sorted.size - 1) else 0.0
        val p95Idx = ((sorted.size - 1) * 0.95).toInt().coerceIn(0, sorted.size - 1)
        return listOf(mean, med, sqrt(variance), sorted[p95Idx])
    }
}
