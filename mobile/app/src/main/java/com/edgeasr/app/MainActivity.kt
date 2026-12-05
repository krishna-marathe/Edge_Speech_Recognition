package com.edgeasr.app

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.google.android.material.bottomnavigation.BottomNavigationView
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : AppCompatActivity() {
    companion object {
        private const val TAG = "EdgeASR"
    }

    private lateinit var engine: WhisperOnnxEngine
    private lateinit var benchmarkRunner: MobileBenchmarkRunner
    private val audioRecorder = AudioRecorder()
    private val uiScope = CoroutineScope(Dispatchers.Main + Job())

    private lateinit var models: List<ModelSpec>
    private var selectedTranscribeModel: ModelSpec? = null
    private var selectedBenchModel: ModelSpec? = null
    private val isBusy = AtomicBoolean(false)
    private val benchCancelFlag = AtomicBoolean(false)
    private val sessionBenchmarks = LinkedHashMap<String, BenchmarkSummary>()

    private val micPermLauncher = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startOrStopMic() else Toast.makeText(this, "Microphone permission denied", Toast.LENGTH_SHORT).show()
    }

    private val wavPickerLauncher = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri != null) transcribeUri(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        val root = findViewById<View>(R.id.rootContainer)
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }

        engine = WhisperOnnxEngine(applicationContext)
        benchmarkRunner = MobileBenchmarkRunner(applicationContext, engine)
        models = engine.loadAvailableModels()
        selectedTranscribeModel = models.firstOrNull()
        selectedBenchModel = models.firstOrNull()

        setupNavigation()
        setupTranscribeTab()
        setupBenchmarkTab()
        setupCompareTab()
        setupAboutTab()
    }

    private fun setupNavigation() {
        val pT = findViewById<View>(R.id.panelTranscribe)
        val pB = findViewById<View>(R.id.panelBenchmark)
        val pC = findViewById<View>(R.id.panelCompare)
        val pA = findViewById<View>(R.id.panelAbout)

        findViewById<BottomNavigationView>(R.id.bottomNav).setOnItemSelectedListener { item ->
            pT.visibility = if (item.itemId == R.id.nav_transcribe) View.VISIBLE else View.GONE
            pB.visibility = if (item.itemId == R.id.nav_benchmark) View.VISIBLE else View.GONE
            pC.visibility = if (item.itemId == R.id.nav_compare) View.VISIBLE else View.GONE
            pA.visibility = if (item.itemId == R.id.nav_about) View.VISIBLE else View.GONE
            if (item.itemId == R.id.nav_compare) refreshCompareTable()
            true
        }
    }

    private fun modelLabels(): List<String> = models.map {
        val avail = if (engine.isModelAvailableOnDevice(it)) "Ready" else "External (ADB)"
        "${it.displayName} | ${it.totalSizeMb} MB | $avail"
    }

    private fun setupTranscribeTab() {
        val spinner = findViewById<Spinner>(R.id.spinnerTranscribeModel)
        val tvStatus = findViewById<TextView>(R.id.tvModelStatus)
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, modelLabels())
        spinner.adapter = adapter
        spinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                selectedTranscribeModel = models[pos]
                val avail = if (engine.isModelAvailableOnDevice(models[pos])) "Ready" else "Not on device (ADB push required)"
                tvStatus.text = "Selected: ${models[pos].id} ($avail)"
            }
            override fun onNothingSelected(p: AdapterView<*>?) {}
        }

        findViewById<Button>(R.id.btnRunSample).setOnClickListener {
            runTranscriptionTask { engine.transcribeBundledSample("audio/sample.wav") }
        }

        findViewById<Button>(R.id.btnImportWav).setOnClickListener {
            wavPickerLauncher.launch(arrayOf("audio/wav", "audio/x-wav", "audio/*"))
        }

        findViewById<Button>(R.id.btnRecordMic).setOnClickListener {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                startOrStopMic()
            } else {
                micPermLauncher.launch(Manifest.permission.RECORD_AUDIO)
            }
        }

        findViewById<Button>(R.id.btnCopyText).setOnClickListener {
            val txt = findViewById<TextView>(R.id.tvTranscription).text.toString()
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            cm.setPrimaryClip(ClipData.newPlainText("EdgeASR", txt))
            Toast.makeText(this, "Copied transcription", Toast.LENGTH_SHORT).show()
        }
    }

    private fun startOrStopMic() {
        val btn = findViewById<Button>(R.id.btnRecordMic)
        val tvStatus = findViewById<TextView>(R.id.tvModelStatus)
        if (audioRecorder.isActive()) {
            btn.text = "Record Mic"
            val audio = audioRecorder.stopRecording()
            if (audio != null) {
                runTranscriptionTask { engine.transcribeAudioData(audio) }
            }
        } else {
            if (isBusy.get()) return
            btn.text = "Stop Recording"
            audioRecorder.startRecording(
                onProgressSec = { sec -> runOnUiThread { tvStatus.text = String.format(Locale.US, "Recording: %.1f / 30.0 s", sec) } },
                onAutoStopped = { audio ->
                    runOnUiThread {
                        btn.text = "Record Mic"
                        runTranscriptionTask { engine.transcribeAudioData(audio) }
                    }
                },
                onError = { err ->
                    runOnUiThread {
                        btn.text = "Record Mic"
                        findViewById<TextView>(R.id.tvTranscribeError).text = err.message
                    }
                }
            )
        }
    }

    private fun transcribeUri(uri: Uri) {
        runTranscriptionTask {
            val e2eStart = System.nanoTime()
            val audio = contentResolver.openInputStream(uri)?.use { WavReader.readWav(it, 16000) }
                ?: throw IllegalStateException("Cannot open selected audio file")
            engine.transcribeAudioData(audio, preStartNano = e2eStart)
        }
    }

    private fun runTranscriptionTask(block: () -> AsrRunMetrics) {
        val spec = selectedTranscribeModel ?: return
        if (!isBusy.compareAndSet(false, true)) return

        val tvStatus = findViewById<TextView>(R.id.tvModelStatus)
        val tvText = findViewById<TextView>(R.id.tvTranscription)
        val tvMetrics = findViewById<TextView>(R.id.tvTranscribeMetrics)
        val tvErr = findViewById<TextView>(R.id.tvTranscribeError)
        tvErr.text = ""
        tvStatus.text = "Loading & running ${spec.id}..."

        uiScope.launch {
            try {
                val (loadMs, memReport, metrics) = withContext(Dispatchers.IO) {
                    val baseMem = MemoryProfiler.captureNow()
                    val lMs = engine.loadModel(spec, intraOpThreads = 4)
                    val afterMem = MemoryProfiler.captureNow()
                    val profiler = MemoryProfiler(20L).apply { start() }
                    val res = block()
                    val mem = profiler.stopAndSummarize(baseMem, afterMem)
                    Triple(lMs, mem, res)
                }

                tvStatus.text = "Done: ${spec.id} (load=${loadMs}ms)"
                tvText.text = metrics.transcription
                tvMetrics.text = String.format(
                    Locale.US,
                    """
                    Model:          %s (%.2f MB)
                    PC Dev WER:     %.2f%% (PC ref, not measured here)
                    Audio Duration: %.3f s
                    Model Load:     %d ms
                    Preprocess:     %d ms
                    Encoder:        %d ms
                    Decoder Step0:  %d ms | Cached: %d ms (Total %d ms)
                    Inference Lat:  %d ms (RTF %.4f | %.1f ms/tok)
                    End-to-End Lat: %d ms (RTF %.4f)
                    Tokens:         %d content (+%d prompt, +%d eos = %d)
                    Sampled Peak PSS: %d KiB (%.1f MiB) | RSS: %d KiB
                    Native / Java Heap: %.1f MiB / %.1f MiB
                    """.trimIndent(),
                    spec.id, spec.totalSizeMb, spec.pcDevWerPct, metrics.audioDurationSec, loadMs,
                    metrics.preprocessMs, metrics.encoderMs, metrics.firstDecoderStepMs, metrics.cachedDecoderMs, metrics.decoderMs,
                    metrics.inferenceLatencyMs, metrics.inferenceRtf, metrics.msPerGeneratedToken,
                    metrics.endToEndLatencyMs, metrics.endToEndRtf,
                    metrics.generatedContentTokens, metrics.promptTokens, metrics.eosTokens, metrics.totalSequenceTokens,
                    memReport.sampledPeakPssKib, memReport.sampledPeakPssKib / 1024.0, memReport.sampledPeakRssKib,
                    memReport.nativeHeapMb, memReport.javaHeapMb
                )
                Log.i(TAG, "TRANSCRIBE ${spec.id}: '${metrics.transcription}' infMs=${metrics.inferenceLatencyMs} rtf=${metrics.inferenceRtf} peakPssKib=${memReport.sampledPeakPssKib}")
            } catch (e: Exception) {
                Log.e(TAG, "Transcribe error", e)
                tvStatus.text = "Error"
                tvErr.text = "${e.javaClass.simpleName}: ${e.message}"
            } finally {
                isBusy.set(false)
            }
        }
    }

    private fun setupBenchmarkTab() {
        val spModel = findViewById<Spinner>(R.id.spinnerBenchModel)
        val spData = findViewById<Spinner>(R.id.spinnerBenchDataset)
        val spThreads = findViewById<Spinner>(R.id.spinnerThreads)
        val spWarmups = findViewById<Spinner>(R.id.spinnerWarmups)
        val spReps = findViewById<Spinner>(R.id.spinnerReps)

        spModel.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, modelLabels())
        spModel.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) { selectedBenchModel = models[pos] }
            override fun onNothingSelected(p: AdapterView<*>?) {}
        }

        spData.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, listOf("sample_wav (1 clip)", "dev_clean_15 (15 clips)"))
        spThreads.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, listOf("4", "1", "2", "8"))
        spWarmups.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, listOf("3", "1", "0"))
        spReps.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, listOf("5", "3", "1"))

        val btnStart = findViewById<Button>(R.id.btnStartBench)
        val btnCancel = findViewById<Button>(R.id.btnCancelBench)
        val tvProg = findViewById<TextView>(R.id.tvBenchProgress)
        val tvRes = findViewById<TextView>(R.id.tvBenchResults)

        btnStart.setOnClickListener {
            val spec = selectedBenchModel ?: return@setOnClickListener
            if (!isBusy.compareAndSet(false, true)) return@setOnClickListener
            benchCancelFlag.set(false)
            btnStart.isEnabled = false
            btnCancel.isEnabled = true

            val datasetMode = if (spData.selectedItemPosition == 1) "dev_clean_15" else "sample_wav"
            val threads = spThreads.selectedItem.toString().toInt()
            val warmups = spWarmups.selectedItem.toString().toInt()
            val reps = spReps.selectedItem.toString().toInt()

            uiScope.launch {
                try {
                    val summary = withContext(Dispatchers.IO) {
                        benchmarkRunner.runBenchmark(spec, datasetMode, threads, warmups, reps, benchCancelFlag) { msg ->
                            runOnUiThread { tvProg.text = msg }
                        }
                    }
                    sessionBenchmarks[spec.id] = summary
                    tvProg.text = "Completed! Exported to ${summary.exportedDir.name}"
                    tvRes.text = String.format(
                        Locale.US,
                        """
                        Model:       %s (threads=%d, w=%d, r=%d)
                        Dataset:     %s
                        Cold Load:   %d ms
                        Mobile WER:  %.2f%% (S=%d, D=%d, I=%d) [basic norm]
                        Inf Latency: mean=%.1f ms | med=%.1f ms | std=%.1f ms | p95=%.1f ms
                        E2E Median:  %.1f ms
                        Agg RTF:     inf=%.4f | e2e=%.4f
                        Peak PSS:    %d KiB (%.1f MiB) [sampled %dms]
                        Energy:      supported=%s | charging=%s | batt=%d%% | thermal=%s
                        Energy Est:  %s (%s)
                        Export Path: %s
                        """.trimIndent(),
                        summary.modelId, summary.threads, summary.warmups, summary.repetitions,
                        summary.datasetId, summary.coldLoadMs,
                        summary.werPercent, summary.substitutions, summary.deletions, summary.insertions,
                        summary.infMeanMs, summary.infMedianMs, summary.infStdMs, summary.infP95Ms,
                        summary.e2eMedianMs, summary.aggregateInfRtf, summary.aggregateE2eRtf,
                        summary.memoryReport.sampledPeakPssKib, summary.memoryReport.sampledPeakPssKib / 1024.0, summary.memoryReport.sampleIntervalMs,
                        summary.energyReport.supported, summary.energyReport.isCharging, summary.energyReport.batteryLevelPct, summary.energyReport.thermalStatus,
                        summary.energyReport.estimatedEnergyJoules?.let { String.format(Locale.US, "%.2f J", it) } ?: "N/A",
                        summary.energyReport.limitationNote,
                        summary.exportedDir.absolutePath
                    )
                    Log.i(TAG, "BENCHMARK ${spec.id}: wer=${summary.werPercent}% infMedMs=${summary.infMedianMs} rtf=${summary.aggregateInfRtf} dir=${summary.exportedDir.absolutePath}")
                } catch (e: Exception) {
                    tvProg.text = "Stopped: ${e.message}"
                    Log.e(TAG, "Benchmark failed", e)
                } finally {
                    isBusy.set(false)
                    btnStart.isEnabled = true
                    btnCancel.isEnabled = false
                }
            }
        }

        btnCancel.setOnClickListener { benchCancelFlag.set(true) }
    }

    private fun setupCompareTab() {
        val btnParity = findViewById<Button>(R.id.btnRunParityCheck)
        val tvParity = findViewById<TextView>(R.id.tvParityOutput)
        btnParity.setOnClickListener {
            val spec = selectedTranscribeModel ?: return@setOnClickListener
            if (!isBusy.compareAndSet(false, true)) return@setOnClickListener
            tvParity.text = "Running parity check for ${spec.id}..."
            uiScope.launch {
                try {
                    val res = withContext(Dispatchers.IO) { engine.runNativeParityCheck(spec) }
                    tvParity.text = String.format(
                        Locale.US,
                        """
                        Parity Model: %s
                        Features:     maxDiff=%.6f | relL2=%.6f
                        Encoder:      maxDiff=%.6f | relL2=%.6f
                        Dec Step0:    maxDiff=%.6f | relL2=%.6f
                        Top-1 Token:  Android=%d vs Python=%d (match=%s)
                        Text Match:   %s
                        """.trimIndent(),
                        res.modelId, res.featuresMaxAbsDiff, res.featuresRelL2,
                        res.encoderMaxAbsDiff, res.encoderRelL2, res.logitsMaxAbsDiff, res.logitsRelL2,
                        res.androidTop1Token, res.pythonTop1Token, res.top1Match, res.transcriptionMatch
                    )
                    Log.i(TAG, "PARITY ${res.modelId}: featRel=${res.featuresRelL2} encRel=${res.encoderRelL2} top1=${res.top1Match}")
                } catch (e: Exception) {
                    tvParity.text = "Parity error: ${e.message}"
                } finally {
                    isBusy.set(false)
                }
            }
        }
        refreshCompareTable()
    }

    private fun refreshCompareTable() {
        val sb = StringBuilder()
        val fp32Bench = sessionBenchmarks["fp32_compact"]
        sb.append("=== PC Reference (dev-clean-100) ===\n")
        for (m in models) {
            sb.append(String.format(Locale.US, "%-26s | %6.2f MB | WER %6.2f%% | RTF %.4f\n", m.id, m.totalSizeMb, m.pcDevWerPct, m.pcInfRtf))
        }
        sb.append("\n=== On-Device Benchmarks (This Session) ===\n")
        if (sessionBenchmarks.isEmpty()) {
            sb.append("No formal on-device benchmarks run in this session yet.\n")
        } else {
            for ((id, b) in sessionBenchmarks) {
                val speedup = if (fp32Bench != null && b.infMedianMs > 0) fp32Bench.infMedianMs / b.infMedianMs else 1.0
                sb.append(
                    String.format(
                        Locale.US,
                        "%-24s | med=%.1fms | RTF=%.4f | WER=%.2f%% | PSS=%dKiB | x%.2f\n",
                        id, b.infMedianMs, b.aggregateInfRtf, b.werPercent, b.memoryReport.sampledPeakPssKib, speedup
                    )
                )
            }
        }
        findViewById<TextView>(R.id.tvCompareTable).text = sb.toString()
    }

    private fun setupAboutTab() {
        val info = """
            EdgeASR — On-Device Whisper Tiny English Quantization
            
            Objective:
            Evaluate quantized Whisper Tiny EN on physical Android hardware for WER, latency, RTF, memory, and energy.
            
            Architecture:
            - Model: openai/whisper-tiny.en (37.76M params)
            - Runtime: ONNX Runtime Android 1.32.0 (CPUExecutionProvider)
            - Audio: 16 kHz mono float32, 80-bin log-Mel (400 FFT, 160 hop)
            - Decoding: Greedy (num_beams=1, do_sample=false, max_new_tokens=224)
            
            Device:
            - ${Build.MANUFACTURER} ${Build.MODEL} (SDK ${Build.VERSION.SDK_INT}, Android ${Build.VERSION.RELEASE})
            - ABIs: ${Build.SUPPORTED_ABIS.joinToString(", ")}
            
            Measurement Notes:
            - Memory: Sampled every 20 ms via Debug.MemoryInfo (PSS) & /proc/self/statm (RSS); not exact HW peak.
            - Energy: BatteryManager current*voltage integration; invalid when USB charging.
            - Offline: Zero INTERNET permission declared.
        """.trimIndent()
        findViewById<TextView>(R.id.tvAboutContent).text = info
    }

    override fun onDestroy() {
        super.onDestroy()
        if (audioRecorder.isActive()) audioRecorder.stopRecording()
        engine.close()
    }
}
