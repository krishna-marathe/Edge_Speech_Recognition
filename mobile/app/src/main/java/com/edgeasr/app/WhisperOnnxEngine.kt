package com.edgeasr.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.abs
import kotlin.math.sqrt

data class ModelSpec(
    val id: String,
    val displayName: String,
    val precision: String,
    val decoderLayout: String,
    val bundled: Boolean,
    val experimental: Boolean,
    val encoderFile: String,
    val decoderFile: String,
    val decoderWithPastFile: String?,
    val totalSizeMb: Double,
    val pcDevWerPct: Double,
    val pcInfRtf: Double
)

data class AsrRunMetrics(
    val transcription: String,
    val promptTokens: Int,
    val generatedContentTokens: Int,
    val eosTokens: Int,
    val totalSequenceTokens: Int,
    val tokenIds: List<Int>,
    val audioDurationSec: Double,
    val preprocessMs: Long,
    val encoderMs: Long,
    val firstDecoderStepMs: Long,
    val cachedDecoderMs: Long,
    val decoderMs: Long,
    val inferenceLatencyMs: Long,
    val endToEndLatencyMs: Long,
    val inferenceRtf: Double,
    val endToEndRtf: Double,
    val msPerGeneratedToken: Double
)

data class ParityCheckResult(
    val modelId: String,
    val featuresMaxAbsDiff: Float,
    val featuresRelL2: Double,
    val encoderMaxAbsDiff: Float,
    val encoderRelL2: Double,
    val logitsMaxAbsDiff: Float,
    val logitsRelL2: Double,
    val top1Match: Boolean,
    val androidTop1Token: Int,
    val pythonTop1Token: Int,
    val transcriptionMatch: Boolean,
    val androidText: String,
    val pythonText: String
)

class WhisperOnnxEngine(private val context: Context) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var encoderSession: OrtSession? = null
    private var decoderSession: OrtSession? = null
    private var decoderWithPastSession: OrtSession? = null
    private var tokenizer: WhisperTokenizer? = null
    private var activeModelSpec: ModelSpec? = null
    private var activeThreads: Int = -1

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
                    decoderLayout = obj.optString("decoder_layout", "merged"),
                    bundled = obj.optBoolean("bundled", true),
                    experimental = obj.optBoolean("experimental", false),
                    encoderFile = obj.getString("encoder_file"),
                    decoderFile = obj.getString("decoder_file"),
                    decoderWithPastFile = if (obj.isNull("decoder_with_past_file")) null else obj.optString("decoder_with_past_file", null),
                    totalSizeMb = obj.getDouble("total_size_mb"),
                    pcDevWerPct = obj.getDouble("pc_dev_wer_pct"),
                    pcInfRtf = obj.getDouble("pc_inf_rtf")
                )
            )
        }
        return list
    }

    fun resolveModelDirectory(spec: ModelSpec): File? {
        if (spec.bundled) {
            return ensureExtractedFromAssets(spec)
        }
        val extDir = File(context.getExternalFilesDir(null), "models/${spec.id}")
        if (hasRequiredFiles(extDir, spec)) return extDir
        val intDir = File(context.filesDir, "models/${spec.id}")
        if (hasRequiredFiles(intDir, spec)) return intDir
        return null
    }

    fun isModelAvailableOnDevice(spec: ModelSpec): Boolean = resolveModelDirectory(spec) != null

    private fun hasRequiredFiles(dir: File, spec: ModelSpec): Boolean {
        if (!dir.isDirectory) return false
        if (!File(dir, spec.encoderFile).isFile) return false
        if (!File(dir, spec.decoderFile).isFile) return false
        if (spec.decoderLayout == "separate" && spec.decoderWithPastFile != null) {
            if (!File(dir, spec.decoderWithPastFile).isFile) return false
        }
        return File(dir, "vocab.json").isFile
    }

    @Synchronized
    fun loadModel(spec: ModelSpec, intraOpThreads: Int = 4, forceReload: Boolean = false): Long {
        if (!forceReload && activeModelSpec?.id == spec.id && activeThreads == intraOpThreads && encoderSession != null) {
            return 0L
        }
        close()

        val modelDir = resolveModelDirectory(spec)
            ?: throw IllegalStateException("Model '${spec.id}' is not staged on device. Push via ADB to Android/data/com.edgeasr.app/files/models/${spec.id}/")

        val t0 = System.nanoTime()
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

        encoderSession = env.createSession(File(modelDir, spec.encoderFile).absolutePath, opts)
        decoderSession = env.createSession(File(modelDir, spec.decoderFile).absolutePath, opts)
        if (spec.decoderLayout == "separate" && spec.decoderWithPastFile != null) {
            decoderWithPastSession = env.createSession(File(modelDir, spec.decoderWithPastFile).absolutePath, opts)
        }
        opts.close()
        activeModelSpec = spec
        activeThreads = intraOpThreads
        return (System.nanoTime() - t0) / 1_000_000L
    }

    private fun ensureExtractedFromAssets(spec: ModelSpec): File {
        val targetDir = File(context.filesDir, "models/${spec.id}")
        targetDir.mkdirs()
        val assetFiles = context.assets.list("models/${spec.id}") ?: emptyArray()
        for (fname in assetFiles) {
            val outFile = File(targetDir, fname)
            val assetSize = try {
                context.assets.openFd("models/${spec.id}/$fname").use { it.length }
            } catch (_: Exception) {
                -1L
            }
            if (!outFile.exists() || (assetSize > 0 && outFile.length() != assetSize)) {
                context.assets.open("models/${spec.id}/$fname").use { input ->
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
        val e2eStart = System.nanoTime()
        val audio = context.assets.open(assetAudioPath).use { WavReader.readWav(it, 16000) }
        return transcribeAudioData(audio, maxNewTokens, preStartNano = e2eStart)
    }

    fun transcribeAudioData(audio: AudioData, maxNewTokens: Int = 224, preStartNano: Long? = null): AsrRunMetrics {
        val encSess = encoderSession ?: throw IllegalStateException("Encoder session not loaded")
        val decSess = decoderSession ?: throw IllegalStateException("Decoder session not loaded")
        val pastSess = decoderWithPastSession ?: decSess
        val isMerged = decoderWithPastSession == null
        val tok = tokenizer ?: throw IllegalStateException("Tokenizer not loaded")

        if (audio.durationSec <= 0.0 || audio.durationSec > 30.0) {
            throw IllegalArgumentException("Audio duration ${audio.durationSec}s exceeds Whisper's (0, 30]s window.")
        }

        val e2eStart = preStartNano ?: System.nanoTime()
        val prepStart = System.nanoTime()
        val features = preprocessor.extractFeatures(audio.samples)
        val prepMs = (System.nanoTime() - prepStart) / 1_000_000L

        val infStart = System.nanoTime()
        val encInputName = encSess.inputNames.first()
        val encShape = longArrayOf(1L, WhisperPreprocessor.N_MELS.toLong(), WhisperPreprocessor.N_FRAMES.toLong())
        val encTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(features), encShape)

        val encResult = encTensor.use { encSess.run(mapOf(encInputName to it)) }
        val encHiddenTensor = encResult.get(0) as OnnxTensor
        val encMs = (System.nanoTime() - infStart) / 1_000_000L

        val decStart = System.nanoTime()
        var step0Ms = 0L
        var cachedMs = 0L

        val generatedIds = ArrayList<Int>(32)
        generatedIds.add(bosTokenId)
        generatedIds.add(noTimestampsTokenId)

        val pastInputNames = pastSess.inputNames.filter { it.startsWith("past_key_values.") }

        try {
            val tStep0 = System.nanoTime()
            val step0Inputs = HashMap<String, OnnxTensor>(pastInputNames.size + 4)
            step0Inputs["input_ids"] = OnnxTensor.createTensor(
                env, LongBuffer.wrap(longArrayOf(bosTokenId.toLong(), noTimestampsTokenId.toLong())), longArrayOf(1L, 2L)
            )
            step0Inputs["encoder_hidden_states"] = encHiddenTensor
            if (isMerged) {
                step0Inputs["use_cache_branch"] = OnnxTensor.createTensor(env, booleanArrayOf(false))
                for (pName in decSess.inputNames.filter { it.startsWith("past_key_values.") }) {
                    step0Inputs[pName] = OnnxTensor.createTensor(env, FloatBuffer.allocate(0), longArrayOf(1L, 6L, 0L, 64L))
                }
            }

            val step0Result = decSess.run(step0Inputs)
            for ((k, t) in step0Inputs) {
                if (k != "encoder_hidden_states") t.close()
            }
            step0Ms = (System.nanoTime() - tStep0) / 1_000_000L

            var nextToken = pickGreedyToken(step0Result.get(0) as OnnxTensor, isFirstStep = true)
            generatedIds.add(nextToken)

            val encoderKvTensors = HashMap<String, OnnxTensor>()
            val decoderKvTensors = HashMap<String, OnnxTensor>()
            for ((idx, outName) in decSess.outputNames.withIndex()) {
                if (outName.startsWith("present.") && outName.contains(".encoder.")) {
                    encoderKvTensors[outName.replaceFirst("present.", "past_key_values.")] = step0Result.get(idx) as OnnxTensor
                } else if (outName.startsWith("present.") && outName.contains(".decoder.")) {
                    decoderKvTensors[outName.replaceFirst("present.", "past_key_values.")] = step0Result.get(idx) as OnnxTensor
                }
            }

            val tCachedStart = System.nanoTime()
            var step = 1
            var activeResultToCloseLater: OrtSession.Result? = step0Result
            while (nextToken != eosTokenId && step < maxNewTokens) {
                val stepInputs = HashMap<String, OnnxTensor>(pastInputNames.size + 4)
                stepInputs["input_ids"] = OnnxTensor.createTensor(
                    env, LongBuffer.wrap(longArrayOf(nextToken.toLong())), longArrayOf(1L, 1L)
                )
                if (pastSess.inputNames.contains("encoder_hidden_states")) {
                    stepInputs["encoder_hidden_states"] = encHiddenTensor
                }
                if (isMerged) {
                    stepInputs["use_cache_branch"] = OnnxTensor.createTensor(env, booleanArrayOf(true))
                }
                for (pName in pastInputNames) {
                    stepInputs[pName] = decoderKvTensors[pName] ?: encoderKvTensors[pName]!!
                }

                val stepResult = pastSess.run(stepInputs)
                stepInputs["input_ids"]?.close()
                stepInputs["use_cache_branch"]?.close()

                nextToken = pickGreedyToken(stepResult.get(0) as OnnxTensor, isFirstStep = false)
                generatedIds.add(nextToken)

                val newDecoderKvs = HashMap<String, OnnxTensor>()
                for ((idx, outName) in pastSess.outputNames.withIndex()) {
                    if (outName.startsWith("present.") && outName.contains(".decoder.")) {
                        newDecoderKvs[outName.replaceFirst("present.", "past_key_values.")] = stepResult.get(idx) as OnnxTensor
                    }
                }
                decoderKvTensors.clear()
                decoderKvTensors.putAll(newDecoderKvs)

                if (activeResultToCloseLater !== step0Result) {
                    activeResultToCloseLater?.close()
                }
                activeResultToCloseLater = stepResult
                step++
            }
            if (activeResultToCloseLater !== step0Result) {
                activeResultToCloseLater?.close()
            }
            step0Result.close()
            cachedMs = (System.nanoTime() - tCachedStart) / 1_000_000L
        } finally {
            encResult.close()
        }

        val decMs = (System.nanoTime() - decStart) / 1_000_000L
        val infMs = (System.nanoTime() - infStart) / 1_000_000L
        val text = tok.decode(generatedIds, skipSpecialTokens = true)
        val e2eMs = (System.nanoTime() - e2eStart) / 1_000_000L

        val promptCount = 2
        val eosCount = if (generatedIds.lastOrNull() == eosTokenId) 1 else 0
        val contentCount = (generatedIds.size - promptCount - eosCount).coerceAtLeast(0)
        val msPerTok = if (contentCount > 0) infMs.toDouble() / contentCount.toDouble() else 0.0

        return AsrRunMetrics(
            transcription = text,
            promptTokens = promptCount,
            generatedContentTokens = contentCount,
            eosTokens = eosCount,
            totalSequenceTokens = generatedIds.size,
            tokenIds = generatedIds,
            audioDurationSec = audio.durationSec,
            preprocessMs = prepMs,
            encoderMs = encMs,
            firstDecoderStepMs = step0Ms,
            cachedDecoderMs = cachedMs,
            decoderMs = decMs,
            inferenceLatencyMs = infMs,
            endToEndLatencyMs = e2eMs,
            inferenceRtf = (infMs / 1000.0) / audio.durationSec,
            endToEndRtf = (e2eMs / 1000.0) / audio.durationSec,
            msPerGeneratedToken = msPerTok
        )
    }

    fun runNativeParityCheck(spec: ModelSpec): ParityCheckResult {
        loadModel(spec, intraOpThreads = 4)
        val encSess = encoderSession!!
        val decSess = decoderSession!!

        val audio = context.assets.open("audio/sample.wav").use { WavReader.readWav(it, 16000) }
        val androidFeatures = preprocessor.extractFeatures(audio.samples)
        val refFeatures = readFloatAsset("fixtures/sample_parity/input_features.f32")
        val (fMax, fRel) = diffStats(refFeatures, androidFeatures)

        val encShape = longArrayOf(1L, 80L, 3000L)
        val encTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(androidFeatures), encShape)
        val encRes = encTensor.use { encSess.run(mapOf(encSess.inputNames.first() to it)) }
        val encHiddenTensor = encRes.get(0) as OnnxTensor
        val androidEnc = FloatArray(1500 * 384)
        encHiddenTensor.floatBuffer.get(androidEnc)
        val refEnc = readFloatAsset("fixtures/sample_parity/encoder_hidden_states.f32")
        val (eMax, eRel) = diffStats(refEnc, androidEnc)

        val step0Inputs = HashMap<String, OnnxTensor>()
        step0Inputs["input_ids"] = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(50257L, 50362L)), longArrayOf(1L, 2L))
        step0Inputs["encoder_hidden_states"] = encHiddenTensor
        if (decoderWithPastSession == null) {
            step0Inputs["use_cache_branch"] = OnnxTensor.createTensor(env, booleanArrayOf(false))
            for (pName in decSess.inputNames.filter { it.startsWith("past_key_values.") }) {
                step0Inputs[pName] = OnnxTensor.createTensor(env, FloatBuffer.allocate(0), longArrayOf(1L, 6L, 0L, 64L))
            }
        }
        val dec0Res = decSess.run(step0Inputs)
        for ((k, t) in step0Inputs) if (k != "encoder_hidden_states") t.close()

        val logitsTensor = dec0Res.get(0) as OnnxTensor
        val androidLogits = FloatArray(2 * 51864)
        logitsTensor.floatBuffer.get(androidLogits)
        val refLogits = readFloatAsset("fixtures/sample_parity/decoder_step0_logits.f32")
        val (lMax, lRel) = diffStats(refLogits, androidLogits)
        val androidTop1 = pickGreedyToken(logitsTensor, isFirstStep = true)

        dec0Res.close()
        encRes.close()

        val metaJson = JSONObject(context.assets.open("fixtures/sample_parity/fixture_meta.json").use { it.readBytes().toString(Charsets.UTF_8) })
        val pyTop1 = metaJson.getInt("decoder_step0_top1_token")
        val pyText = metaJson.getString("expected_transcription")
        val fullRes = transcribeAudioData(audio)

        return ParityCheckResult(
            modelId = spec.id,
            featuresMaxAbsDiff = fMax,
            featuresRelL2 = fRel,
            encoderMaxAbsDiff = eMax,
            encoderRelL2 = eRel,
            logitsMaxAbsDiff = lMax,
            logitsRelL2 = lRel,
            top1Match = androidTop1 == pyTop1,
            androidTop1Token = androidTop1,
            pythonTop1Token = pyTop1,
            transcriptionMatch = fullRes.transcription == pyText,
            androidText = fullRes.transcription,
            pythonText = pyText
        )
    }

    private fun readFloatAsset(path: String): FloatArray {
        val bytes = context.assets.open(path).use { it.readBytes() }
        val out = FloatArray(bytes.size / 4)
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out)
        return out
    }

    private fun diffStats(ref: FloatArray, cand: FloatArray): Pair<Float, Double> {
        val n = minOf(ref.size, cand.size)
        var maxD = 0f
        var sumSqDiff = 0.0
        var sumSqRef = 0.0
        for (i in 0 until n) {
            val d = abs(ref[i] - cand[i])
            if (d > maxD) maxD = d
            sumSqDiff += d.toDouble() * d.toDouble()
            sumSqRef += ref[i].toDouble() * ref[i].toDouble()
        }
        val relL2 = if (sumSqRef > 0.0) sqrt(sumSqDiff / sumSqRef) else 0.0
        return Pair(maxD, relL2)
    }

    private fun pickGreedyToken(logitsTensor: OnnxTensor, isFirstStep: Boolean): Int {
        val shape = logitsTensor.info.shape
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
        decoderWithPastSession?.close()
        encoderSession = null
        decoderSession = null
        decoderWithPastSession = null
        activeModelSpec = null
        activeThreads = -1
    }
}
