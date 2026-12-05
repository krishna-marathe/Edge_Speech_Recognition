package com.edgeasr.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.os.Debug
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.nio.LongBuffer

data class ModelSpec(
    val id: String,
    val displayName: String,
    val precision: String,
    val totalSizeMb: Double,
    val pcDevWerPct: Double,
    val pcInfRtf: Double
)

data class AsrRunMetrics(
    val transcription: String,
    val tokenIds: List<Int>,
    val audioDurationSec: Double,
    val modelLoadMs: Long,
    val encoderMs: Long,
    val decoderMs: Long,
    val inferenceLatencyMs: Long,
    val endToEndLatencyMs: Long,
    val inferenceRtf: Double,
    val endToEndRtf: Double,
    val pssKb: Int,
    val nativeHeapMb: Double,
    val javaHeapMb: Double
)

class WhisperOnnxEngine(private val context: Context) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var encoderSession: OrtSession? = null
    private var decoderSession: OrtSession? = null
    private var tokenizer: WhisperTokenizer? = null
    private var activeModelSpec: ModelSpec? = null

    private var bosTokenId = 50257
    private var eosTokenId = 50256
    private var noTimestampsTokenId = 50362
    private val suppressTokens = HashSet<Int>()
    private val beginSuppressTokens = HashSet<Int>()

    private val preprocessor by lazy { WhisperPreprocessor(context) }

    fun loadAvailableModels(): List<ModelSpec> {
        val jsonStr = context.assets.open("models/manifest.json").use {
            it.readBytes().toString(Charsets.UTF_8)
        }
        val arr = JSONObject(jsonStr).getJSONArray("models")
        val list = ArrayList<ModelSpec>(arr.length())
        for (i in 0 until arr.length()) {
            val obj = arr.getJSONObject(i)
            list.add(
                ModelSpec(
                    id = obj.getString("id"),
                    displayName = obj.getString("display_name"),
                    precision = obj.getString("precision"),
                    totalSizeMb = obj.getDouble("total_size_mb"),
                    pcDevWerPct = obj.getDouble("pc_dev_wer_pct"),
                    pcInfRtf = obj.getDouble("pc_inf_rtf")
                )
            )
        }
        return list
    }

    @Synchronized
    fun loadModel(spec: ModelSpec, intraOpThreads: Int = 4): Long {
        if (activeModelSpec?.id == spec.id && encoderSession != null && decoderSession != null) {
            return 0L
        }
        close()

        val t0 = System.nanoTime()
        val modelDir = ensureExtractedToFilesDir(spec.id)
        loadGenerationConfig(File(modelDir, "generation_config.json"))
        tokenizer = WhisperTokenizer(modelDir)

        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(intraOpThreads)
            setInterOpNumThreads(1)
            setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            try {
                addConfigEntry("session.intra_op.allow_spinning", "0")
            } catch (_: Exception) {
            }
        }

        encoderSession = env.createSession(File(modelDir, "encoder_model.onnx").absolutePath, opts)
        decoderSession = env.createSession(File(modelDir, "decoder_model_merged.onnx").absolutePath, opts)
        opts.close()
        activeModelSpec = spec
        return (System.nanoTime() - t0) / 1_000_000L
    }

    private fun ensureExtractedToFilesDir(modelId: String): File {
        val targetDir = File(context.filesDir, "models/$modelId")
        targetDir.mkdirs()
        val assetFiles = context.assets.list("models/$modelId") ?: emptyArray()
        for (fname in assetFiles) {
            val outFile = File(targetDir, fname)
            val assetSize = try {
                context.assets.openFd("models/$modelId/$fname").use { it.length }
            } catch (_: Exception) {
                -1L
            }
            if (!outFile.exists() || (assetSize > 0 && outFile.length() != assetSize)) {
                context.assets.open("models/$modelId/$fname").use { input ->
                    outFile.outputStream().use { output ->
                        input.copyTo(output, bufferSize = 65536)
                    }
                }
            }
        }
        return targetDir
    }

    private fun loadGenerationConfig(genFile: File) {
        suppressTokens.clear()
        beginSuppressTokens.clear()
        if (!genFile.isFile) return
        val g = JSONObject(genFile.readText(Charsets.UTF_8))
        bosTokenId = g.optInt("bos_token_id", 50257)
        eosTokenId = g.optInt("eos_token_id", 50256)
        noTimestampsTokenId = g.optInt("no_timestamps_token_id", 50362)
        g.optJSONArray("suppress_tokens")?.let { arr ->
            for (i in 0 until arr.length()) suppressTokens.add(arr.getInt(i))
        }
        g.optJSONArray("begin_suppress_tokens")?.let { arr ->
            for (i in 0 until arr.length()) beginSuppressTokens.add(arr.getInt(i))
        }
    }

    fun transcribeBundledSample(assetAudioPath: String = "audio/sample.wav", maxNewTokens: Int = 224): AsrRunMetrics {
        val encSess = encoderSession ?: throw IllegalStateException("Encoder session not loaded")
        val decSess = decoderSession ?: throw IllegalStateException("Decoder session not loaded")
        val tok = tokenizer ?: throw IllegalStateException("Tokenizer not loaded")

        val e2eStart = System.nanoTime()
        val audio = context.assets.open(assetAudioPath).use { WavReader.readWav(it, 16000) }
        val features = preprocessor.extractFeatures(audio.samples)

        val infStart = System.nanoTime()
        val encInputName = encSess.inputNames.first()
        val encShape = longArrayOf(1L, WhisperPreprocessor.N_MELS.toLong(), WhisperPreprocessor.N_FRAMES.toLong())
        val encTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(features), encShape)

        val encResult = encTensor.use { encSess.run(mapOf(encInputName to it)) }
        val encHiddenTensor = encResult.get(0) as OnnxTensor
        val encMs = (System.nanoTime() - infStart) / 1_000_000L

        val decStart = System.nanoTime()
        val generatedIds = ArrayList<Int>(32)
        generatedIds.add(bosTokenId)
        generatedIds.add(noTimestampsTokenId)

        // Discover past KV input names from decoder_model_merged.onnx
        val pastInputNames = decSess.inputNames.filter { it.startsWith("past_key_values.") }
        val pastOutputNames = decSess.outputNames.filter { it.startsWith("present.") }

        try {
            // Step 0: use_cache_branch = false with empty past_decoder_sequence_length=0
            val step0Inputs = HashMap<String, OnnxTensor>(pastInputNames.size + 4)
            step0Inputs["input_ids"] = OnnxTensor.createTensor(
                env, LongBuffer.wrap(longArrayOf(bosTokenId.toLong(), noTimestampsTokenId.toLong())), longArrayOf(1L, 2L)
            )
            step0Inputs["encoder_hidden_states"] = encHiddenTensor
            step0Inputs["use_cache_branch"] = OnnxTensor.createTensor(env, booleanArrayOf(false))
            for (pName in pastInputNames) {
                val emptyShape = if (pName.contains(".decoder.")) longArrayOf(1L, 6L, 0L, 64L) else longArrayOf(1L, 6L, 0L, 64L)
                step0Inputs[pName] = OnnxTensor.createTensor(env, FloatBuffer.allocate(0), emptyShape)
            }

            var prevResult: OrtSession.Result? = decSess.run(step0Inputs)
            // Close step0 temporary input tensors (except shared encHiddenTensor)
            for ((k, t) in step0Inputs) {
                if (k != "encoder_hidden_states") t.close()
            }

            var nextToken = pickGreedyToken(prevResult!!.get(0) as OnnxTensor, isFirstStep = true)
            generatedIds.add(nextToken)

            // Keep encoder cross-attention KVs from step 0 and self-attention KVs updated each step
            val encoderKvTensors = HashMap<String, OnnxTensor>()
            val decoderKvTensors = HashMap<String, OnnxTensor>()
            for ((idx, outName) in decSess.outputNames.withIndex()) {
                if (outName.startsWith("present.") && outName.contains(".encoder.")) {
                    val pastKey = outName.replaceFirst("present.", "past_key_values.")
                    encoderKvTensors[pastKey] = prevResult.get(idx) as OnnxTensor
                } else if (outName.startsWith("present.") && outName.contains(".decoder.")) {
                    val pastKey = outName.replaceFirst("present.", "past_key_values.")
                    decoderKvTensors[pastKey] = prevResult.get(idx) as OnnxTensor
                }
            }

            var step = 1
            var activeResultToCloseLater: OrtSession.Result? = prevResult
            while (nextToken != eosTokenId && step < maxNewTokens) {
                val stepInputs = HashMap<String, OnnxTensor>(pastInputNames.size + 4)
                stepInputs["input_ids"] = OnnxTensor.createTensor(
                    env, LongBuffer.wrap(longArrayOf(nextToken.toLong())), longArrayOf(1L, 1L)
                )
                stepInputs["encoder_hidden_states"] = encHiddenTensor
                stepInputs["use_cache_branch"] = OnnxTensor.createTensor(env, booleanArrayOf(true))
                for (pName in pastInputNames) {
                    stepInputs[pName] = decoderKvTensors[pName] ?: encoderKvTensors[pName]!!
                }

                val stepResult = decSess.run(stepInputs)
                stepInputs["input_ids"]?.close()
                stepInputs["use_cache_branch"]?.close()

                nextToken = pickGreedyToken(stepResult.get(0) as OnnxTensor, isFirstStep = false)
                generatedIds.add(nextToken)

                // Update decoder self-attn KV references before closing previous step result
                val newDecoderKvs = HashMap<String, OnnxTensor>()
                for ((idx, outName) in decSess.outputNames.withIndex()) {
                    if (outName.startsWith("present.") && outName.contains(".decoder.")) {
                        val pastKey = outName.replaceFirst("present.", "past_key_values.")
                        newDecoderKvs[pastKey] = stepResult.get(idx) as OnnxTensor
                    }
                }
                decoderKvTensors.clear()
                decoderKvTensors.putAll(newDecoderKvs)

                // Keep step-0 result alive (holds encoder KVs), close intermediate step results
                if (activeResultToCloseLater !== prevResult) {
                    activeResultToCloseLater?.close()
                }
                activeResultToCloseLater = stepResult
                step++
            }
            if (activeResultToCloseLater !== prevResult) {
                activeResultToCloseLater?.close()
            }
            prevResult.close()
        } finally {
            encResult.close()
        }

        val decMs = (System.nanoTime() - decStart) / 1_000_000L
        val infMs = (System.nanoTime() - infStart) / 1_000_000L
        val text = tok.decode(generatedIds, skipSpecialTokens = true)
        val e2eMs = (System.nanoTime() - e2eStart) / 1_000_000L

        val memInfo = Debug.MemoryInfo()
        Debug.getMemoryInfo(memInfo)
        val rt = Runtime.getRuntime()
        val javaHeapMb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
        val nativeHeapMb = Debug.getNativeHeapAllocatedSize() / (1024.0 * 1024.0)

        return AsrRunMetrics(
            transcription = text,
            tokenIds = generatedIds,
            audioDurationSec = audio.durationSec,
            modelLoadMs = 0L,
            encoderMs = encMs,
            decoderMs = decMs,
            inferenceLatencyMs = infMs,
            endToEndLatencyMs = e2eMs,
            inferenceRtf = (infMs / 1000.0) / audio.durationSec,
            endToEndRtf = (e2eMs / 1000.0) / audio.durationSec,
            pssKb = memInfo.totalPss,
            nativeHeapMb = nativeHeapMb,
            javaHeapMb = javaHeapMb
        )
    }

    private fun pickGreedyToken(logitsTensor: OnnxTensor, isFirstStep: Boolean): Int {
        val shape = logitsTensor.info.shape // [1, seq, vocab]
        val seqLen = shape[1].toInt()
        val vocabSize = shape[2].toInt()
        val buf = logitsTensor.floatBuffer
        val offset = (seqLen - 1) * vocabSize

        var bestId = eosTokenId
        var bestScore = Float.NEGATIVE_INFINITY
        for (v in 0 until vocabSize) {
            if (suppressTokens.contains(v)) continue
            if (isFirstStep && beginSuppressTokens.contains(v)) continue
            val score = buf.get(offset + v)
            if (score > bestScore) {
                bestScore = score
                bestId = v
            }
        }
        return bestId
    }

    @Synchronized
    fun close() {
        encoderSession?.close()
        decoderSession?.close()
        encoderSession = null
        decoderSession = null
        activeModelSpec = null
    }
}
