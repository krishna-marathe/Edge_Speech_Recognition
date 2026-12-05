package com.edgeasr.app

import android.os.Bundle
import android.util.Log
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.Spinner
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

class MainActivity : AppCompatActivity() {
    companion object {
        private const val TAG = "EdgeASR"
    }

    private lateinit var engine: WhisperOnnxEngine
    private lateinit var models: List<ModelSpec>
    private var selectedModel: ModelSpec? = null
    private var isRunning = false
    private val uiScope = CoroutineScope(Dispatchers.Main + Job())

    private lateinit var spinnerModel: Spinner
    private lateinit var tvModelStatus: TextView
    private lateinit var btnRunSample: Button
    private lateinit var tvTranscription: TextView
    private lateinit var tvMetrics: TextView
    private lateinit var tvError: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        spinnerModel = findViewById(R.id.spinnerModel)
        tvModelStatus = findViewById(R.id.tvModelStatus)
        btnRunSample = findViewById(R.id.btnRunSample)
        tvTranscription = findViewById(R.id.tvTranscription)
        tvMetrics = findViewById(R.id.tvMetrics)
        tvError = findViewById(R.id.tvError)

        engine = WhisperOnnxEngine(applicationContext)
        models = engine.loadAvailableModels()
        selectedModel = models.firstOrNull()

        val adapter = ArrayAdapter(
            this,
            android.R.layout.simple_spinner_item,
            models.map { "${it.displayName} (${it.totalSizeMb} MB)" }
        )
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        spinnerModel.adapter = adapter

        spinnerModel.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                selectedModel = models[position]
                tvModelStatus.text = "Selected: ${selectedModel?.id} (${selectedModel?.totalSizeMb} MB)"
            }

            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }

        btnRunSample.setOnClickListener {
            if (!isRunning) {
                runBundledInference()
            }
        }
    }

    private fun runBundledInference() {
        val spec = selectedModel ?: return
        isRunning = true
        btnRunSample.isEnabled = false
        tvError.text = ""
        tvModelStatus.text = "Loading ${spec.id} on CPU (4 threads)..."

        uiScope.launch {
            try {
                val (loadMs, metrics) = withContext(Dispatchers.IO) {
                    val lMs = engine.loadModel(spec, intraOpThreads = 4)
                    val res = engine.transcribeBundledSample("audio/sample.wav")
                    Pair(lMs, res)
                }

                tvModelStatus.text = "Loaded: ${spec.id} (${loadMs} ms)"
                tvTranscription.text = metrics.transcription

                val summary = String.format(
                    Locale.US,
                    """
                    Model:          %s
                    Size (assets):  %.2f MB
                    PC Dev WER:     %.2f%% (PC ref, not measured on phone)
                    Audio Duration: %.3f s
                    Model Load:     %d ms
                    Encoder Time:   %d ms
                    Decoder Time:   %d ms
                    Inference Lat:  %d ms (RTF %.4f)
                    End-to-End Lat: %d ms (RTF %.4f)
                    Tokens:         %d
                    PSS / Native / Java: %d KB / %.1f MB / %.1f MB
                    """.trimIndent(),
                    spec.id,
                    spec.totalSizeMb,
                    spec.pcDevWerPct,
                    metrics.audioDurationSec,
                    loadMs,
                    metrics.encoderMs,
                    metrics.decoderMs,
                    metrics.inferenceLatencyMs,
                    metrics.inferenceRtf,
                    metrics.endToEndLatencyMs,
                    metrics.endToEndRtf,
                    metrics.tokenIds.size,
                    metrics.pssKb,
                    metrics.nativeHeapMb,
                    metrics.javaHeapMb
                )
                tvMetrics.text = summary
                Log.i(TAG, "SUCCESS ${spec.id}: text='${metrics.transcription}' infMs=${metrics.inferenceLatencyMs} rtf=${metrics.inferenceRtf}")
            } catch (e: Exception) {
                Log.e(TAG, "Inference failed", e)
                tvModelStatus.text = "Error"
                tvError.text = "${e.javaClass.simpleName}: ${e.message}"
            } finally {
                isRunning = false
                btnRunSample.isEnabled = true
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        engine.close()
    }
}
