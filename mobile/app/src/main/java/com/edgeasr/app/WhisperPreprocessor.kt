package com.edgeasr.app

import android.content.Context
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.sin

class WhisperPreprocessor(context: Context) {
    companion object {
        const val SAMPLE_RATE = 16000
        const val N_FFT = 400
        const val HOP_LENGTH = 160
        const val N_SAMPLES = 480000 // 30s * 16000
        const val N_FRAMES = 3000
        const val N_MELS = 80
        const val N_BINS = N_FFT / 2 + 1 // 201
    }

    private val hannWindow = FloatArray(N_FFT) { n ->
        (0.5 * (1.0 - cos(2.0 * PI * n / N_FFT.toDouble()))).toFloat()
    }

    // Mel filterbank [201, 80] loaded from Transformers WhisperFeatureExtractor fixture
    private val melFilters: FloatArray = loadMelFilters(context)

    // Precomputed DFT cos/sin tables [201 * 400] for exact N_FFT=400 STFT
    private val dftCos = FloatArray(N_BINS * N_FFT)
    private val dftSin = FloatArray(N_BINS * N_FFT)

    init {
        for (k in 0 until N_BINS) {
            val base = k * N_FFT
            val angleStep = -2.0 * PI * k / N_FFT.toDouble()
            for (n in 0 until N_FFT) {
                val angle = angleStep * n
                dftCos[base + n] = cos(angle).toFloat()
                dftSin[base + n] = sin(angle).toFloat()
            }
        }
    }

    private fun loadMelFilters(context: Context): FloatArray {
        val bytes = context.assets.open("dsp/mel_filters_201x80.f32").use { it.readBytes() }
        val expectedBytes = N_BINS * N_MELS * 4
        require(bytes.size == expectedBytes) {
            "Unexpected mel_filters_201x80.f32 size: ${bytes.size} != $expectedBytes"
        }
        val fb = FloatArray(N_BINS * N_MELS)
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(fb)
        return fb
    }

    /**
     * Convert 16 kHz mono float32 waveform to Whisper [1, 80, 3000] log-Mel spectrogram.
     */
    fun extractFeatures(waveform: FloatArray): FloatArray {
        // Pad or truncate to 480,000 samples
        val paddedAudio = FloatArray(N_SAMPLES)
        val copyLen = minOf(waveform.size, N_SAMPLES)
        System.arraycopy(waveform, 0, paddedAudio, 0, copyLen)

        // Reflect pad N_FFT / 2 = 200 samples on both sides for center=True STFT
        val pad = N_FFT / 2
        val stftInput = FloatArray(N_SAMPLES + 2 * pad)
        System.arraycopy(paddedAudio, 0, stftInput, pad, N_SAMPLES)
        for (i in 0 until pad) {
            stftInput[pad - 1 - i] = paddedAudio[(i + 1).coerceAtMost(N_SAMPLES - 1)]
            stftInput[pad + N_SAMPLES + i] = paddedAudio[(N_SAMPLES - 2 - i).coerceAtLeast(0)]
        }

        // Compute power spectrogram + mel projection for 3000 frames -> [80, 3000]
        val logMel = FloatArray(N_MELS * N_FRAMES)
        val windowed = FloatArray(N_FFT)
        val power = FloatArray(N_BINS)
        var maxLogVal = Float.NEGATIVE_INFINITY

        for (t in 0 until N_FRAMES) {
            val start = t * HOP_LENGTH
            for (n in 0 until N_FFT) {
                windowed[n] = stftInput[start + n] * hannWindow[n]
            }

            for (k in 0 until N_BINS) {
                val base = k * N_FFT
                var re = 0f
                var im = 0f
                for (n in 0 until N_FFT) {
                    val x = windowed[n]
                    re += x * dftCos[base + n]
                    im += x * dftSin[base + n]
                }
                power[k] = re * re + im * im
            }

            for (m in 0 until N_MELS) {
                var melEnergy = 0f
                for (k in 0 until N_BINS) {
                    melEnergy += power[k] * melFilters[k * N_MELS + m]
                }
                val logVal = log10(max(melEnergy, 1e-10f))
                logMel[m * N_FRAMES + t] = logVal
                if (logVal > maxLogVal) {
                    maxLogVal = logVal
                }
            }
        }

        // Dynamic range clipping and Whisper normalization
        val minClamp = maxLogVal - 8.0f
        for (i in logMel.indices) {
            val clamped = max(logMel[i], minClamp)
            logMel[i] = (clamped + 4.0f) / 4.0f
        }
        return logMel
    }
}
